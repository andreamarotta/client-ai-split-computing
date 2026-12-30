"""Imagenette inputs for the journal campaigns + split-equivalence check (run on rtx4090 from ~/splitai).
1. Preprocess the Imagenette val set (3925 images, 10 ImageNet classes) as the ONNX Model Zoo Gluon models expect:
   RGB, resize shorter side to 256 (bilinear), centre crop 224, /255, mean (0.485,0.456,0.406), std (0.229,0.224,0.225), NCHW.
2. Top-1 accuracy of the whole R50 / R152 / VGG-19 on it (1000-way argmax vs the ImageNet index of the wnid).
3. Re-extract every head/tail with onnx.utils.extract_model, compare md5 with the deployed files, and check on all
   images that head+tail reproduces the whole model (top-1 agreement, max |logit difference|), fp32 on CUDA.
Outputs in ~/datasets/imagenette: val224.npy, val_labels.npy, val_sub200.npy (+labels), prep_results.json."""
import os, glob, json, hashlib, time, numpy as np, onnx, onnx.utils, onnxruntime as ort
from PIL import Image
D = os.path.expanduser("~/datasets/imagenette"); SRC = os.path.join(D, "imagenette2-320", "val"); EQ = os.path.expanduser("~/splitai/eq")
WNID = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497, "n03394916": 566,
        "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]; STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
def prep(p):
    im = Image.open(p).convert("RGB"); w, h = im.size; s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR); w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2; im = im.crop((l, t, l + 224, t + 224))
    x = np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0
    return (x - MEAN) / STD
files = sorted(glob.glob(os.path.join(SRC, "*", "*.JPEG")))
res = {"n_images": len(files), "preprocessing": "RGB, resize short side 256 bilinear, centre crop 224, /255, ImageNet mean/std, NCHW"}
t0 = time.time()
X = np.stack([prep(f) for f in files]).astype(np.float32); Y = np.array([WNID[f.split("/")[-2]] for f in files])
np.save(os.path.join(D, "val224.npy"), X); np.save(os.path.join(D, "val_labels.npy"), Y)
rng = np.random.default_rng(0); sub = np.concatenate([rng.choice(np.where(Y == c)[0], 20, replace=False) for c in sorted(set(Y))])
np.save(os.path.join(D, "val_sub200.npy"), X[sub]); np.save(os.path.join(D, "val_sub200_labels.npy"), Y[sub])
res["subset200_files"] = [os.path.relpath(files[i], SRC) for i in sub]
print("preprocessed %d images in %.0f s, shape %s" % (len(X), time.time() - t0, X.shape), flush=True)

prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
def sess(p): return ort.InferenceSession(p, providers=prov)
def run_all(s, xs):
    n = s.get_inputs()[0].name; return np.concatenate([s.run(None, {n: xs[i:i + 1]})[0].reshape(1, -1) for i in range(len(xs))])
def run_split(h, t, xs):
    hn, tn = h.get_inputs()[0].name, t.get_inputs()[0].name
    return np.concatenate([t.run(None, {tn: h.run(None, {hn: xs[i:i + 1]})[0]})[0].reshape(1, -1) for i in range(len(xs))])
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
os.makedirs(EQ, exist_ok=True)
DEPLOYED = {"head_cut6_gap.onnx": "6c90c9002880a5591ba5bbc1c9ffd09d", "vhead_cut1_pool1.onnx": "579744e8f2b78dbbe621ac1a36897741",
            "vhead_cut2_pool2.onnx": "c31a60fd98422530dfa23b79ca3f2d5e", "vhead_cut3_pool3.onnx": "2091494ef0f469a49a78e6888fdb4db8",
            "vhead_cut4_pool4.onnx": "a0f7b7b32aa79527b2ec0e8ee27dca9e", "vhead_cut5_pool5.onnx": "8ac70a2184cbcdd581322e0caf72aeea",
            "vhead_cut6_fc1.onnx": "22f022e455aa6df4b9266a5324a3e272"}
res["accuracy_top1"] = {}; res["equivalence"] = {}
for model, full, hp, tp, mf in [("r50", "resnet50.onnx", "head_", "tail_", "manifest.json"), ("vgg", "vgg19.onnx", "vhead_", "vtail_", "vgg_manifest.json"),
                                ("r152", "resnet152.onnx", None, None, None)]:
    t0 = time.time(); ref = run_all(sess(full), X); top = ref.argmax(1)
    res["accuracy_top1"][model] = float((top == Y).mean()); print("%s whole model top-1 %.4f (%.0f s)" % (model, res["accuracy_top1"][model], time.time() - t0), flush=True)
    if not mf: continue
    gin = onnx.load(full, load_external_data=False).graph; gi, go = gin.input[0].name, gin.output[0].name
    for cut, info in [(k, v) for k, v in json.load(open(mf)).items() if not k.startswith("_")]:
        hf, tf = os.path.join(EQ, hp + cut + ".onnx"), os.path.join(EQ, tp + cut + ".onnx")
        onnx.utils.extract_model(full, hf, [gi], [info["tensor"]], check_model=False)
        onnx.utils.extract_model(full, tf, [info["tensor"]], [go], check_model=False)
        out = run_split(sess(hf), sess(tf), X); d = np.abs(out - ref)
        e = {"tensor": info["tensor"], "top1_agree": float((out.argmax(1) == top).mean()), "max_abs_logit_diff": float(d.max()),
             "mean_abs_logit_diff": float(d.mean()), "head_md5": md5(hf), "tail_md5": md5(tf),
             "deployed_tail_md5": md5(tp + cut + ".onnx") if os.path.exists(tp + cut + ".onnx") else None,
             "deployed_head_md5": DEPLOYED.get(hp + cut + ".onnx")}
        e["head_matches_deployed"] = (e["deployed_head_md5"] == e["head_md5"]) if e["deployed_head_md5"] else None
        e["tail_matches_deployed"] = (e["deployed_tail_md5"] == e["tail_md5"]) if e["deployed_tail_md5"] else None
        res["equivalence"]["%s:%s" % (model, cut)] = e
        print("%s %-13s agree %.4f max|dlogit| %.2e  head==deployed %s tail==deployed %s" % (model, cut, e["top1_agree"], e["max_abs_logit_diff"],
              e["head_matches_deployed"], e["tail_matches_deployed"]), flush=True)
        json.dump(res, open(os.path.join(D, "prep_results.json"), "w"), indent=1)
json.dump(res, open(os.path.join(D, "prep_results.json"), "w"), indent=1); print("DONE", flush=True)
