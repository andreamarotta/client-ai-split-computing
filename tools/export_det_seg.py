"""Export YOLOv8n/s (detection, multi-tensor cuts) and DeepLabV3-MobileNetV3 (segmentation) for campaign G, same layout
as export_cv_extra.py: <full>.onnx (static, clients), <full>_dyn.onnx (servers), <hp><cut>.onnx heads (static),
<tp><cut>.onnx tails (dynamic batch, one input per tensor of the cut), <key>_manifest.json. A YOLO cut after layer k
carries every earlier output that a later layer still reads (after the backbone: P3, P4, P5).
Inputs: COCO128 images, letterboxed 640 /255 (YOLO) and resized 512 + ImageNet normalisation (DeepLab), first 64.
Usage: python export_det_seg.py OUTDIR COCO128_IMAGES_DIR"""
import sys, os, json, glob, numpy as np, torch, torch.nn as nn, onnxruntime as ort
from PIL import Image
torch.set_grad_enabled(False)
OUT, IMG = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
files = sorted(glob.glob(os.path.join(IMG, "*.jpg")))[:64]
def letterbox(im, s=640):
    w, h = im.size; r = min(s / w, s / h); nw, nh = round(w * r), round(h * r)
    can = Image.new("RGB", (s, s), (114, 114, 114)); can.paste(im.resize((nw, nh), Image.BILINEAR), ((s - nw) // 2, (s - nh) // 2))
    return np.asarray(can, dtype=np.float32).transpose(2, 0, 1) / 255.0
YX = np.stack([letterbox(Image.open(f).convert("RGB")) for f in files]).astype(np.float32)
mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]; std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
SX = np.stack([(np.asarray(Image.open(f).convert("RGB").resize((512, 512), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 255.0 - mean) / std
               for f in files]).astype(np.float32)
np.save(os.path.join(OUT, "yolo_in64.npy"), YX); np.save(os.path.join(OUT, "seg_in64.npy"), SX)
print("inputs", YX.shape, SX.shape, flush=True)

class F(nn.Module):
    def __init__(s, f, mods): super().__init__(); s.f = f; s.mods = nn.ModuleList(mods)
    def forward(s, *x): return s.f(*x)
def export(m, args, path, inames, onames, dyn):
    torch.onnx.export(m.eval(), args, path, input_names=inames, output_names=onames, opset_version=17, dynamo=False,
                      do_constant_folding=True, dynamic_axes={n: {0: "b"} for n in inames + onames} if dyn else None)
def ortrun(path, xs):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); return s.run(None, {i.name: x for i, x in zip(s.get_inputs(), xs)})

def yolo(name):
    from ultralytics import YOLO
    dm = YOLO(name + ".pt").model.float().eval().fuse()
    L = dm.model; det = L[-1]; det.export = True; det.format = "onnx"; det.dynamic = False
    for m in dm.modules():
        if hasattr(m, "inplace"): m.inplace = False
    def run(x, start, end, cache):
        for i in range(start, end):
            m = L[i]; f = m.f
            inp = (cache[i - 1] if f == -1 else cache[f]) if isinstance(f, int) else [cache[i - 1] if j == -1 else cache[j] for j in f]
            cache[i] = m(inp)
        return cache
    def needed(k):   # outputs <= k that a layer > k reads (k itself feeds k+1)
        need = {k}
        for i in range(k + 1, len(L)):
            fs = [L[i].f] if isinstance(L[i].f, int) else L[i].f
            need |= {j for j in fs if j != -1 and j <= k}
        return sorted(need)
    def full(x):
        c = run(x, 0, len(L), {-1: x}); y = c[len(L) - 1]; return y[0] if isinstance(y, (tuple, list)) else y
    cuts = []
    for k in (2, 4, 6, 9, 21):
        nd = needed(k)
        def head(x, k=k, nd=nd): c = run(x, 0, k + 1, {-1: x}); return tuple(c[j] for j in nd)
        def tail(*ts, k=k, nd=nd):
            c = dict(zip(nd, ts)); c = run(None, k + 1, len(L), c); y = c[len(L) - 1]; return y[0] if isinstance(y, (tuple, list)) else y
        cuts.append(("cut%d_l%d" % (len(cuts) + 1, k), head, tail, ["t%d" % j for j in nd]))
    return dm, full, cuts, YX
def seg():
    import torchvision
    m = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights="COCO_WITH_VOC_LABELS_V1").eval(); m.aux_classifier = None
    bb = list(m.backbone.children()); B = nn.Sequential(*bb); C = m.classifier
    up = lambda t: torch.nn.functional.interpolate(t, size=(512, 512), mode="bilinear", align_corners=False)
    full = lambda x: up(C(B(x)))
    cuts = [("cut1_f3", lambda x: B[:4](x), lambda t: up(C(B[4:](t))), ["cut"]), ("cut2_f6", lambda x: B[:7](x), lambda t: up(C(B[7:](t))), ["cut"]),
            ("cut3_f12", lambda x: B[:13](x), lambda t: up(C(B[13:](t))), ["cut"]), ("cut4_bb", lambda x: B(x), lambda t: up(C(t)), ["cut"]),
            ("cut5_head", lambda x: C(B(x)), lambda t: up(t), ["cut"])]
    return m, full, cuts, SX

REG = {"yolov8n": (lambda: yolo("yolov8n"), "yolov8n.onnx", "ynhead_", "yntail_"),
       "yolov8s": (lambda: yolo("yolov8s"), "yolov8s.onnx", "yshead_", "ystail_"),
       "seg": (seg, "deeplabv3mnv3.onnx", "shead_", "stail_")}
res = {}
for key, (fn, fname, hp, tp) in REG.items():
    if os.environ.get("ONLY") and key not in os.environ["ONLY"].split(","): continue
    mod, full, cuts, xs = fn(); x0 = torch.from_numpy(xs[:1]); N = 8
    export(F(full, [mod]), (x0,), os.path.join(OUT, fname), ["input"], ["output"], False)
    export(F(full, [mod]), (x0,), os.path.join(OUT, fname.replace(".onnx", "_dyn.onnx")), ["input"], ["output"], True)
    ref = [ortrun(os.path.join(OUT, fname), [xs[i:i + 1]])[0] for i in range(N)]
    db = float(np.abs(ortrun(os.path.join(OUT, fname.replace(".onnx", "_dyn.onnx")), [xs[:2]])[0] - np.concatenate(ref[:2])).max())
    r = {"full": fname, "out_shape": list(ref[0].shape), "dyn_batch2_maxdiff": db, "cuts": {}}
    man = {"_io": {"input": "input", "output": "output", "input_shape": list(xs[:1].shape)}}
    for cut, h, t, inames in cuts:
        hp_, tp_ = os.path.join(OUT, hp + cut + ".onnx"), os.path.join(OUT, tp + cut + ".onnx")
        mids = h(x0); mids = mids if isinstance(mids, tuple) else (mids,)
        export(F(h, [mod]), (x0,), hp_, ["input"], inames, False); export(F(t, [mod]), mids, tp_, inames, ["output"], True)
        md = max(float(np.abs(ortrun(tp_, ortrun(hp_, [xs[i:i + 1]]))[0] - ref[i]).max()) for i in range(N))
        man[cut] = {"tensors": inames, "shapes": [list(m.shape) for m in mids]}
        r["cuts"][cut] = {"shapes": [list(m.shape) for m in mids], "bytes_fp32": int(sum(m.numel() for m in mids) * 4), "maxdiff_vs_full": md}
        print(key, cut, r["cuts"][cut], flush=True)
    json.dump(man, open(os.path.join(OUT, key + "_manifest.json"), "w"), indent=1); res[key] = r
json.dump(res, open(os.path.join(OUT, "export_det_seg_results.json"), "w"), indent=1)
