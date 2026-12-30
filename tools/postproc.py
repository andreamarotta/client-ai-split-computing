"""Post-processing shared by load_server (server side) and twometer_matrix (local placement), so both placements
do the same work. yolo: decode the raw (1, 4+C, A) YOLOv8 output, confidence filter, class-aware NMS, return
(N, 6) float32 boxes [x1, y1, x2, y2, score, cls] (what a detector actually sends back, not the 2.8 MB raw map)."""
import numpy as np

def nms(b, s, iou):
    x1, y1, x2, y2 = b.T; area = (x2 - x1) * (y2 - y1); order = s.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) <= iou]
    return np.array(keep, dtype=np.int64)

def yolo_post(out, conf=0.25, iou=0.45, max_det=300):
    p = out[0] if out.ndim == 3 else out                   # (4+C, A)
    sc = p[4:]; cls = sc.argmax(0); s = sc[cls, np.arange(sc.shape[1])]
    m = s > conf
    if not m.any(): return np.zeros((0, 6), np.float32)
    cx, cy, w, h = p[:4, m]; b = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1); s = s[m]; c = cls[m]
    k = nms(b + (c * 4096.0)[:, None], s, iou)[:max_det]   # class offset: one NMS for all classes
    return np.concatenate([b[k], s[k, None], c[k, None].astype(np.float32)], 1).astype(np.float32)

def seg_post(out):
    """(1, C, H, W) class scores -> (1, H, W) uint8 label mask (what a segmentation service returns)."""
    return out.argmax(1).astype(np.uint8)

POST = {"yolov8n": yolo_post, "yolov8s": yolo_post, "seg": seg_post}
def post_for(key):
    """key 'model' or 'model:cut' -> function(list of outputs) -> list of outputs to return, or None."""
    f = POST.get(key.split(":")[0])
    return (lambda outs: [f(outs[0])]) if f else None
