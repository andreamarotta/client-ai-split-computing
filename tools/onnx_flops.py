"""FLOPs (2 x multiply-accumulates of Conv, ConvTranspose, Gemm, MatMul) of every full model and server tail, batch 1;
head FLOPs = full - tail. Shapes from ONNX shape inference after fixing every symbolic dimension to 1.
Usage (on a6000, from ~/splitai): venv/bin/python tools/onnx_flops.py --out flops.json"""
import argparse, json, os
import numpy as np
import onnx
from onnx import shape_inference, numpy_helper

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
MODELS = {"r50": ("resnet50.onnx", "tail_", "manifest.json"), "vgg": ("vgg19.onnx", "vtail_", "vgg_manifest.json"),
          "r152": ("resnet152.onnx", None, None), "mnv3": ("mobilenetv3l_dyn.onnx", "mtail_", "mnv3_manifest.json"),
          "effb0": ("efficientnetb0_dyn.onnx", "etail_", "effb0_manifest.json"), "deits": ("deit_s_dyn.onnx", "dtail_", "deits_manifest.json"),
          "dqn": ("dqn_pong_dyn.onnx", "qtail_", "dqn_manifest.json"), "yolov8n": ("yolov8n_dyn.onnx", None, None),
          "yolov8s": ("yolov8s_dyn.onnx", None, None), "seg": ("deeplabv3mnv3_dyn.onnx", None, None)}


INSHAPE = {"yolov8n": [1, 3, 640, 640], "yolov8s": [1, 3, 640, 640], "seg": [1, 3, 512, 512]}


def flops(path, inshape=None):
    m = onnx.load(path)
    if inshape:                                            # models with symbolic spatial size (detection, segmentation)
        for d, v in zip(m.graph.input[0].type.tensor_type.shape.dim, inshape): d.Clear(); d.dim_value = v
    for vi in list(m.graph.input) + list(m.graph.output):
        for d in vi.type.tensor_type.shape.dim:
            if not d.HasField("dim_value"): d.dim_value = 1
    m = shape_inference.infer_shapes(m)
    shp = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        shp[vi.name] = [d.dim_value if d.HasField("dim_value") else 1 for d in vi.type.tensor_type.shape.dim]
    for t in m.graph.initializer: shp[t.name] = list(t.dims)
    if inshape:                                            # static inference loses shapes after Split/Resize: probe with ORT
        import onnxruntime as ort, copy
        mm = copy.deepcopy(onnx.load(path)); have = {o.name for o in mm.graph.output}
        for nm in dict.fromkeys(o for n in mm.graph.node if n.op_type in ("Conv", "ConvTranspose", "Gemm", "MatMul")
                                for o in (n.input[0], n.output[0])):
            if nm not in have and nm not in shp.keys() - {v.name for v in m.graph.value_info}: mm.graph.output.append(onnx.helper.make_empty_tensor_value_info(nm)); have.add(nm)
        sess = ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"])
        outs = sess.run(None, {sess.get_inputs()[0].name: np.zeros(inshape, np.float32)})
        for o, v in zip(sess.get_outputs(), outs): shp[o.name] = list(v.shape)
    tot = 0
    for n in m.graph.node:
        if n.op_type in ("Conv", "ConvTranspose"):
            w = shp.get(n.input[1]); y = shp.get(n.output[0])
            if not w or not y: continue
            g = next((at.i for at in n.attribute if at.name == "group"), 1)
            if n.op_type == "Conv": tot += 2 * np.prod(y) * np.prod(w[1:])
            else: tot += 2 * np.prod(shp.get(n.input[0])) * w[1] * np.prod(w[2:])
        elif n.op_type in ("Gemm", "MatMul"):
            A, B, Y = shp.get(n.input[0]), shp.get(n.input[1]), shp.get(n.output[0])
            if not A or not Y: continue
            k = A[-1] if n.op_type == "MatMul" or not any(at.name == "transA" and at.i for at in n.attribute) else A[-2]
            tot += 2 * np.prod(Y) * k
    return float(tot) / 1e9


out = {}
for key, (full, tp, mf) in MODELS.items():
    out[key] = {"full": flops(full, INSHAPE.get(key))}
    if tp and os.path.exists(mf):
        for c in json.load(open(mf)):
            if c.startswith("_"): continue
            f = tp + c + ".onnx"
            if not os.path.exists(f): f = tp + c + "_dyn.onnx"
            if os.path.exists(f): out[key][c] = {"tail": flops(f)}; out[key][c]["head"] = out[key]["full"] - out[key][c]["tail"]
    print(key, json.dumps(out[key]), flush=True)
json.dump(out, open(a.out, "w"), indent=1)
