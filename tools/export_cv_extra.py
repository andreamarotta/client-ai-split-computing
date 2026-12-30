"""Export the campaign-G vision models (MobileNetV3-L, EfficientNet-B0, DeiT-S, DQN Nature CNN) as ONNX, plus one
head (input -> cut) and one tail (cut -> logits) per cut, in the same layout as R50/VGG: <full>.onnx, <hp><cut>.onnx on
the clients, <tp><cut>.onnx + <key>_manifest.json on the servers. Heads and tails are exported from the PyTorch
sub-modules (static batch 1, opset 17); load_server makes the batch dimension dynamic itself.
Checks: head->tail logits equal the full model (max abs diff) and ImageNet top-1 on the Imagenette subset.
Usage: python export_cv_extra.py OUTDIR val_sub200.npy val_sub200_labels.npy [dqn_frames.npy]"""
import sys, os, json, numpy as np, torch, torch.nn as nn, onnxruntime as ort
torch.set_grad_enabled(False)
OUT, XS, YS = sys.argv[1], sys.argv[2], sys.argv[3]; DQNX = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(OUT, exist_ok=True)
class F(nn.Module):
    def __init__(s, f, mods): super().__init__(); s.f = f; s.mods = nn.ModuleList(mods)
    def forward(s, x): return s.f(x)
def export(m, x, path, iname, oname, dyn=False):
    """dyn: dynamic batch (server side: tails and <full>_dyn.onnx); static batch 1 for the clients (NPU, TensorRT)."""
    torch.onnx.export(m.eval(), x, path, input_names=[iname], output_names=[oname], opset_version=17, dynamo=False, do_constant_folding=True,
                      dynamic_axes={iname: {0: "b"}, oname: {0: "b"}} if dyn else None)
def ortrun(path, x):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); return s.run(None, {s.get_inputs()[0].name: x})[0]

def mnv3():
    import torchvision
    m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V1").eval(); f, c = m.features, m.classifier
    gap = lambda x: m.avgpool(f(x))
    cuts = [("cut1_f3", lambda x: f[:4](x), lambda t: c(torch.flatten(m.avgpool(f[4:](t)), 1))),
            ("cut2_f6", lambda x: f[:7](x), lambda t: c(torch.flatten(m.avgpool(f[7:](t)), 1))),
            ("cut3_f12", lambda x: f[:13](x), lambda t: c(torch.flatten(m.avgpool(f[13:](t)), 1))),
            ("cut4_f16", lambda x: f(x), lambda t: c(torch.flatten(m.avgpool(t), 1))),
            ("cut5_gap", gap, lambda t: c(torch.flatten(t, 1))),
            ("cut6_fc1", lambda x: c[:2](torch.flatten(gap(x), 1)), lambda t: c[3](t))]
    return m, cuts, (1, 3, 224, 224)
def effb0():
    import torchvision
    m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1").eval(); f, c = m.features, m.classifier
    tail = lambda k: (lambda t: c(torch.flatten(m.avgpool(f[k:](t)), 1)))
    cuts = [("cut1_f2", lambda x: f[:3](x), tail(3)), ("cut2_f3", lambda x: f[:4](x), tail(4)),
            ("cut3_f5", lambda x: f[:6](x), tail(6)), ("cut4_f7", lambda x: f[:8](x), tail(8)),
            ("cut5_f8", lambda x: f(x), tail(9)), ("cut6_gap", lambda x: m.avgpool(f(x)), lambda t: c(torch.flatten(t, 1)))]
    return m, cuts, (1, 3, 224, 224)
def deits():
    import timm
    m = timm.create_model("deit_small_patch16_224", pretrained=True).eval()
    def emb(x): return m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))
    def head(k): return lambda x: m.blocks[:k](emb(x))
    def tail(k): return lambda t: m.forward_head(m.norm(m.blocks[k:](t)))
    cuts = [("cut1_embed", emb, tail(0)), ("cut2_b3", head(3), tail(3)), ("cut3_b6", head(6), tail(6)),
            ("cut4_b9", head(9), tail(9)), ("cut5_b12", head(12), tail(12)),
            ("cut6_cls", lambda x: m.forward_head(m.forward_features(x), pre_logits=True), lambda t: m.head(t))]
    return m, cuts, (1, 3, 224, 224)
def dqn():
    """Nature CNN of SB3 DQN (Pong); weights from policy.pth when present in OUT/dqn_policy.pth, else seeded random."""
    cnn = nn.Sequential(nn.Conv2d(4, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
    lin = nn.Sequential(nn.Linear(3136, 512), nn.ReLU()); q = nn.Linear(512, 6)
    p = os.path.join(OUT, "dqn_policy.pth")
    if os.path.exists(p):
        sd = torch.load(p, map_location="cpu")
        cnn.load_state_dict({k.split("cnn.")[1]: v for k, v in sd.items() if k.startswith("q_net.features_extractor.cnn.")})
        lin.load_state_dict({k.split("linear.")[1]: v for k, v in sd.items() if k.startswith("q_net.features_extractor.linear.")})
        q.load_state_dict({k.split("q_net.q_net.0.")[1]: v for k, v in sd.items() if k.startswith("q_net.q_net.")})
        print("dqn: trained SB3 weights")
    else: torch.manual_seed(0); print("dqn: RANDOM weights")
    full = nn.Sequential(cnn, lin, q).eval()
    cuts = [("cut1_c1", lambda x: cnn[:2](x), lambda t: q(lin(cnn[2:](t)))), ("cut2_c3", lambda x: cnn(x), lambda t: q(lin(t))),
            ("cut3_fc1", lambda x: lin(cnn(x)), lambda t: q(t))]
    return full, cuts, (1, 4, 84, 84)

REG = {"mnv3": (mnv3, "mobilenetv3l.onnx", "mhead_", "mtail_"), "effb0": (effb0, "efficientnetb0.onnx", "ehead_", "etail_"),
       "deits": (deits, "deit_s.onnx", "dhead_", "dtail_"), "dqn": (dqn, "dqn_pong.onnx", "qhead_", "qtail_")}
X = np.load(XS).astype(np.float32); Y = np.load(YS)
res = json.load(open(os.path.join(OUT, "export_results.json"))) if os.path.exists(os.path.join(OUT, "export_results.json")) else {}
for key, (fn, full, hp, tp) in REG.items():
    if os.environ.get("ONLY") and key not in os.environ["ONLY"].split(","): continue
    m, cuts, shp = fn()
    if key == "dqn":
        xs = np.load(DQNX).astype(np.float32) if DQNX else np.random.default_rng(0).random((200,) + shp[1:], dtype=np.float32)
    else: xs = X
    x0 = torch.from_numpy(xs[:1])
    export(m, x0, os.path.join(OUT, full), "input", "output")
    export(m, x0, os.path.join(OUT, full.replace(".onnx", "_dyn.onnx")), "input", "output", dyn=True)
    xb = torch.from_numpy(xs[:4]); db = np.abs(ortrun(os.path.join(OUT, full.replace(".onnx", "_dyn.onnx")), xs[:4]) - m(xb).numpy()).max()
    ref = np.concatenate([ortrun(os.path.join(OUT, full), xs[i:i + 1]) for i in range(len(xs))])
    tm = (ref - np.concatenate([m(torch.from_numpy(xs[i:i + 1])).numpy() for i in range(len(xs))])).__abs__().max()
    r = {"full": full, "onnx_vs_torch_maxdiff": float(tm), "dyn_batch4_maxdiff": float(db), "cuts": {}}
    if key != "dqn": r["top1"] = float((ref.argmax(1) == Y).mean())
    man = {"_io": {"input": "input", "output": "output", "input_shape": list(shp)}}
    for cut, h, t in cuts:
        hpth, tpth = os.path.join(OUT, hp + cut + ".onnx"), os.path.join(OUT, tp + cut + ".onnx")
        mid = h(x0); export(F(h, [m]), x0, hpth, "input", "cut"); export(F(t, [m]), mid, tpth, "cut", "output", dyn=True)
        midb = h(torch.from_numpy(xs[:4])); tb = np.abs(ortrun(tpth, midb.numpy()) - t(midb).numpy()).max()
        out = np.concatenate([ortrun(tpth, ortrun(hpth, xs[i:i + 1])) for i in range(len(xs))])
        man[cut] = {"tensor": "cut", "shape": list(mid.shape)}
        r["cuts"][cut] = {"shape": list(mid.shape), "bytes_fp32": int(mid.numel() * 4), "maxdiff_vs_full": float(np.abs(out - ref).max()),
                          "same_argmax": float((out.argmax(1) == ref.argmax(1)).mean()), "tail_batch4_maxdiff": float(tb)}
    json.dump(man, open(os.path.join(OUT, key + "_manifest.json"), "w"), indent=1)
    res[key] = r; print(key, json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(OUT, "export_results.json"), "w"), indent=1)
json.dump(res, open(os.path.join(OUT, "export_results.json"), "w"), indent=1)
