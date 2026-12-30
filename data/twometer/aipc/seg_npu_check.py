"""Seg (DeepLabV3-MobileNetV3) on the AI PC: OpenVINO NPU vs CPU (fp32 precision hint) on the 64 inputs of block 6.
Pixel agreement of the argmax masks, per-class IoU of NPU vs CPU, class histogram, and max abs logit difference."""
import numpy as np, openvino as ov
core = ov.Core(); X = np.load("seg_in64.npy").astype(np.float32)
m = core.read_model("deeplabv3mnv3.onnx")
if not m.inputs[0].get_partial_shape().is_static: m.reshape({m.inputs[0].get_any_name(): [1] + list(X.shape[1:])})
cpu = core.compile_model(m, "CPU", {"INFERENCE_PRECISION_HINT": "f32"}).create_infer_request()
npu = core.compile_model(m, "NPU").create_infer_request()
agree, inter, union, dmax, hc, hn = [], np.zeros(21), np.zeros(21), 0.0, np.zeros(21), np.zeros(21)
for i in range(len(X)):
    x = X[i:i + 1]
    cpu.infer({0: x}); a = cpu.get_output_tensor(0).data.copy()
    npu.infer({0: x}); b = npu.get_output_tensor(0).data.copy()
    ma, mb = a.argmax(1), b.argmax(1); agree.append((ma == mb).mean()); dmax = max(dmax, float(np.abs(a - b).max()))
    for c in range(a.shape[1]):
        inter[c] += np.logical_and(ma == c, mb == c).sum(); union[c] += np.logical_or(ma == c, mb == c).sum()
    hc += np.bincount(ma.ravel(), minlength=21)[:21]; hn += np.bincount(mb.ravel(), minlength=21)[:21]
iou = inter[union > 0] / union[union > 0]
print("out shape", a.shape, "dtype", b.dtype)
print("pixel agreement NPU vs CPU: mean %.4f min %.4f" % (np.mean(agree), np.min(agree)))
print("IoU NPU vs CPU over %d present classes: mean %.3f min %.3f" % (len(iou), iou.mean(), iou.min()))
print("max |logit diff| %.3f" % dmax)
print("class share CPU:", np.round(hc / hc.sum(), 3).tolist())
print("class share NPU:", np.round(hn / hn.sum(), 3).tolist())
