"""Campaign C, offline: top-1 accuracy and payload of the cut tensors under each wire codec (fp32, fp16, int8, int8z),
on the 200 Imagenette validation images (val_sub200). Head (client part) and tail (server part) run with ONNX Runtime
CPU; the tensor goes through the same encode (twometer_matrix.encode) and decode (load_server.decode_tensor) as on the
testbed. Usage (on a6000, from ~/splitai): venv/bin/python tools/codec_acc.py --dir codec_acc --out codec_acc.json"""
import argparse, json, os, sys, zlib, time
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_server import decode_tensor

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="codec_acc", help="heads + val_sub200.npy + labels")
ap.add_argument("--tails", default=".", help="directory with the server tails")
ap.add_argument("--zlevel", type=int, default=1); ap.add_argument("--out", required=True)
a = ap.parse_args()
CODECS = ["fp32", "fp16", "int8", "int8z"]
MODELS = {"r50": ("head_", "tail_", "manifest.json"), "vgg": ("vhead_", "vtail_", "vgg_manifest.json"),
          "deits": ("dhead_", "dtail_", "deits_manifest.json")}


def encode(t, codec):        # identical to twometer_matrix.encode
    t = np.ascontiguousarray(t, dtype=np.float32)
    if codec == "fp32": return {"shape": list(t.shape), "nbytes": t.nbytes, "dtype": "float32"}, t.tobytes()
    if codec == "fp16":
        h = t.astype(np.float16); return {"shape": list(t.shape), "nbytes": h.nbytes, "dtype": "float16"}, h.tobytes()
    lo, hi = float(t.min()), float(t.max()); scale = (hi - lo) / 255.0 or 1.0
    q = np.clip(np.rint((t - lo) * (1.0 / scale)), 0, 255).astype(np.uint8)
    spec = {"shape": list(t.shape), "dtype": "uint8", "q": {"lo": lo, "scale": scale}}
    p = q.tobytes()
    if codec == "int8z": p = zlib.compress(p, a.zlevel); spec["z"] = 1
    elif codec != "int8": raise ValueError(codec)
    spec["nbytes"] = len(p); return spec, p


def sess(p):
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]); return s, s.get_inputs()[0].name


X = np.load(os.path.join(a.dir, "val_sub200.npy")).astype(np.float32); Y = np.load(os.path.join(a.dir, "val_sub200_labels.npy"))
res = []
for m, (hp, tp, mf) in MODELS.items():
    for cut in [c for c in json.load(open(os.path.join(a.tails, mf))) if not c.startswith("_")]:
        hf, tf = os.path.join(a.dir, hp + cut + ".onnx"), os.path.join(a.tails, tp + cut + ".onnx")
        if not (os.path.exists(hf) and os.path.exists(tf)): print("skip", m, cut, flush=True); continue
        (h, hn), (t, tn) = sess(hf), sess(tf)
        st = {c: {"correct": 0, "agree": 0, "bytes": 0, "enc_s": 0.0} for c in CODECS}
        for i in range(len(X)):
            z = h.run(None, {hn: X[i:i + 1]})[0]; ref = None
            for c in CODECS:
                t0 = time.perf_counter(); spec, p = encode(z, c); st[c]["enc_s"] += time.perf_counter() - t0
                x = decode_tensor(p, spec); x = x.reshape([1] + list(x.shape[1:]))
                pred = int(np.argmax(t.run(None, {tn: x})[0]))
                if c == "fp32": ref = pred
                st[c]["correct"] += pred == int(Y[i]); st[c]["agree"] += pred == ref; st[c]["bytes"] += len(p)
        n = len(X)
        for c in CODECS:
            r = {"model": m, "cut": cut, "codec": c, "top1": st[c]["correct"] / n, "agree_fp32": st[c]["agree"] / n,
                 "bytes": st[c]["bytes"] / n, "enc_ms_a6000": 1e3 * st[c]["enc_s"] / n}
            res.append(r)
            print("%-5s %-13s %-5s top1 %.3f agree %.3f bytes %9.0f enc %.2f ms" % (m, cut, c, r["top1"], r["agree_fp32"], r["bytes"], r["enc_ms_a6000"]), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
print("DONE")
