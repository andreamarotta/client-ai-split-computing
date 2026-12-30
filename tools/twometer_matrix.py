"""Two-meter client matrix (run ON the client, from ~/splitai). Every window is bracketed at the same instants by
  - the GPM-8213 at the CLIENT wall (--cm, default 192.0.2.3),
  - the GPM-8213 at the SERVER wall (--sm, default 192.0.2.1),
  - the client's on-board sensor (RAPL via energy.py/powercap, INA3221 via energy.py on Jetson, none on the Pi),
  - the server's RAPL+NVML via load_server ebegin/eend.
Both integrators run for the whole campaign; a window is the WH difference around the timed loop only (model
load and warm-up are outside the window).

Axes (each a comma list): --models (r50, vgg, r152) x --bg (server background rate, req/s, internal Poisson load
on --bg-key; 0 = none) x --bands (native, Mbit/s) x --fps (max = back-to-back, or frames per second, open loop
with frame dropping) x placements (--placements auto = local, cut0 and every cut whose head file is on the client).
With --bg > 0 a background-only window is measured first: the incremental server cost of the client's inferences
is (server wall J - background W * dt) / n.
Backends: ort (ONNX Runtime CPU) | trt (TensorRT engines, Jetson) | ov:NPU | ov:CPU | ov:GPU (OpenVINO, AI PC).
Inputs: --inputs file.npy (N,3,224,224 float32, preprocessed), cycled; default one fixed random tensor."""
import argparse, json, os, sys, time, socket, subprocess, glob, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpm8213
from postproc import post_for

ap = argparse.ArgumentParser()
ap.add_argument("--srv", required=True); ap.add_argument("--port", type=int, default=6010)
ap.add_argument("--backend", default="ort"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--cm", default="192.0.2.3"); ap.add_argument("--cr", type=float, default=0.2, help="client meter current range [A]")
ap.add_argument("--sm", default="192.0.2.1"); ap.add_argument("--sr", type=float, default=5.0, help="server meter current range [A]")
ap.add_argument("--T", type=float, default=20.0, help="window length [s] (at least --min-frames frames; back-to-back extends up to --T-max)")
ap.add_argument("--min-frames", type=int, default=30); ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--T-max", type=float, default=180.0, help="back-to-back: extend the window past T until --min-frames frames, at most T-max [s]")
ap.add_argument("--only", default=None, help="run only these model:bw:placement triples, e.g. r50:20M:cut2_stage1,vgg:5M:cut0 (bw native|20M|5M)")
ap.add_argument("--models", default="r50"); ap.add_argument("--placements", default="auto")
ap.add_argument("--bands", default="native,20,5"); ap.add_argument("--fps", default="max")
ap.add_argument("--netem", default="0", help="extra RTT on the server egress to this client: ms or ms/loss%%, e.g. 0,10,50,10/1")
ap.add_argument("--bg", default="0"); ap.add_argument("--bg-key", default="r50:cut0")
ap.add_argument("--inputs", default=None); ap.add_argument("--labels", default=None, help=".npy of ImageNet indices: top-1 per window")
ap.add_argument("--lowmem", action="store_true", help="drop the sessions of the previous placement (Pi, Jetson)")
ap.add_argument("--idle", type=float, default=30.0); ap.add_argument("--settle", type=float, default=3.0)
ap.add_argument("--shape", default="client", choices=["client", "server"], help="htb on the client egress, or police on the server ingress (Jetson)")
ap.add_argument("--iface", default=None); ap.add_argument("--pre", default=None); ap.add_argument("--post", default=None)
ap.add_argument("--shape-down", action="store_true", help="also limit the server->client direction to the same rate (netem rate)")
ap.add_argument("--wdir", default="whisper", help="directory holding the Whisper models (wt = tiny.en, wb = base.en) and audio16.npz/json")
ap.add_argument("--wdec", default="auto", help="Whisper decoder backend on the client: auto (ort, or ov:CPU with an ov backend) | ort | ov:CPU | ov:GPU")
ap.add_argument("--codecs", default="fp32", help="tensor codecs for the split placements (cut0 and Whisper stay fp32): fp32,fp16,int8,int8z (int8 = per-tensor asymmetric uint8, int8z = int8 + zlib)")
ap.add_argument("--zlevel", type=int, default=1, help="zlib level for int8z")
ap.add_argument("--out", required=True); ap.add_argument("--dry", action="store_true", help="fake 10 W meters: test the pipeline without the Insteks")
a = ap.parse_args()

def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
IF = a.iface or sh("ip route get %s | grep -oP 'dev \\K\\S+'" % a.srv).stdout.strip()

# ---- wire protocol
def recvn(c, n):
    b = bytearray()
    while len(b) < n:
        d = c.recv(min(1 << 20, n - len(b)))
        if not d: raise ConnectionError
        b += d
    return bytes(b)
def rpc(c, obj, payload=b""):
    h = json.dumps(obj).encode(); c.sendall(len(h).to_bytes(4, "big") + h + payload)
    r = json.loads(recvn(c, int.from_bytes(recvn(c, 4), "big")))
    if "t_srv_ms" in r:
        blob = recvn(c, int.from_bytes(recvn(c, 4), "big")); r["_logits"] = blob; outs = []; o = 0
        for t in r.get("outs") or [{"shape": [len(blob) // 4], "dtype": "float32"}]:
            dt = np.dtype(t["dtype"]); n = int(np.prod(t["shape"])) * dt.itemsize
            outs.append(np.frombuffer(blob[o:o + n], dtype=dt).reshape(t["shape"])); o += n
        r["_outs"] = outs
    return r
def conn():
    c = socket.create_connection((a.srv, a.port), timeout=600); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); return c

# ---- bandwidth
ctrl = None
def crpc(obj):
    """Control-channel call; reconnects once if the server dropped the control connection (seen on aipc, 2026-11-27:
    BrokenPipe on every later window of a block)."""
    global ctrl
    try: return rpc(ctrl, obj)
    except OSError as e:
        print("ctrl reconnect after %r" % e, flush=True)
        try: ctrl.close()
        except OSError: pass
        ctrl = conn(); return rpc(ctrl, obj)
def net_clear():
    if a.shape == "server":
        if ctrl is not None: crpc({"cmd": "shape", "mbit": None})
        return
    sh("sudo -n tc qdisc del dev %s root 2>/dev/null" % IF)
def net_set(bw):
    CUR_BW[0] = bw; net_clear()
    if bw is None: return
    if a.shape == "server":
        r = crpc({"cmd": "shape", "mbit": bw})
        if not r.get("ok"): raise RuntimeError("server shaping failed: %s" % r)
        return
    r = sh(("sudo -n tc qdisc add dev {i} root handle 1: htb default 30 && sudo -n tc class add dev {i} parent 1: classid 1:30 htb rate 10gbit && "
            "sudo -n tc class add dev {i} parent 1: classid 1:10 htb rate {b}mbit ceil {b}mbit && "
            "sudo -n tc filter add dev {i} protocol ip parent 1: prio 1 u32 match ip dport {p} 0xffff flowid 1:10").format(i=IF, b=bw, p=a.port))
    if r.returncode: raise RuntimeError("tc failed: " + r.stderr)

CUR_BW = [None]
def netem_set(spec):
    ms, loss = (spec.split("/") + ["0"])[:2]; ms, loss = float(ms), float(loss)
    r = crpc({"cmd": "netem", "ms": ms, "loss": loss, "rate": CUR_BW[0] if a.shape_down else None})
    if not r.get("ok"): raise RuntimeError("netem failed: %s" % r)
    return ms, loss
def app_rtt(n=30):
    """Median application round trip of a tiny control message (includes the netem delay)."""
    v = []
    for _ in range(n):
        t = time.perf_counter(); crpc({"cmd": "stats"}); v.append(time.perf_counter() - t)
    return 1e3 * float(np.median(v))

# ---- client on-board sensor
class NoSensor:
    doms = {}
    def read(self): return time.perf_counter(), {}
    def delta(self, s0, s1): return s1[0] - s0[0], {}
def client_sensor():
    try:
        from energy import Rapl; s = Rapl()
        if s.doms: return s
    except Exception: pass
    doms = {}
    for d in glob.glob("/sys/class/powercap/intel-rapl:*") + glob.glob("/sys/class/powercap/intel-rapl:*/intel-rapl:*:*"):
        try: open(d + "/energy_uj").read(); doms[open(d + "/name").read().strip()] = (d + "/energy_uj", int(open(d + "/max_energy_range_uj").read()))
        except Exception: pass
    if not doms: return NoSensor()
    class R:
        def __init__(s): s.doms = doms
        def read(s): return time.perf_counter(), {k: int(open(p).read()) for k, (p, _) in doms.items()}
        def delta(s, s0, s1): return s1[0] - s0[0], {k: ((s1[1][k] - s0[1][k]) % doms[k][1]) / 1e6 for k in doms}
    return R()

# ---- inputs and inference backends
INPUTS = {"dqn": ("dqn_frames200.npy", None), "yolov8n": ("yolo_in64.npy", None), "yolov8s": ("yolo_in64.npy", None),
          "seg": ("seg_in64.npy", None)}            # models with their own inputs (no labels); others use --inputs/--labels
_inp = {}
WHISPER = {"wt": "wt", "wb": "wb"}                     # Whisper tiny.en / base.en: inputs are the 16 LibriSpeech clips (int16)
WERC = [0, 0, 0]                                        # word errors, reference words, generated tokens in the current window
def inputs_for(model):
    if model in WHISPER and model not in _inp:
        z = np.load(os.path.join(a.wdir, "audio16.npz")); _inp[model] = ([z["a%d" % i] for i in range(len(z.files))], None, [0])
    if model not in _inp:
        f, yf = INPUTS.get(model, (a.inputs, a.labels))
        x = np.load(f).astype(np.float32) if f else np.random.default_rng(42).standard_normal((1, 3, 224, 224), dtype=np.float32)
        if x.ndim == 3: x = x[None]
        _inp[model] = ([np.ascontiguousarray(x[i:i + 1]) for i in range(len(x))], np.load(yf) if yf else None, [0])
    return _inp[model]
X = inputs_for("_default")[0]
cur_model = ["_default"]; last_y = [None]; correct = [0]
def next_x():
    xs, ys, cur = inputs_for(cur_model[0]); i = cur[0] % len(xs); cur[0] += 1
    last_y[0] = int(ys[i]) if ys is not None else None; return xs[i]
def score(logits):
    if last_y[0] is not None and int(np.argmax(logits)) == last_y[0]: correct[0] += 1
# every runner returns the LIST of its outputs (heads of YOLO-like models have several)
def make_runner(onnx_path):
    kind = a.backend
    if kind == "ort":
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
        s = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
        return lambda inp: s.run(None, {n: inp})
    if kind == "trt":
        from trt_common import build_or_load, MultiRunner
        r = MultiRunner(build_or_load(onnx_path, onnx_path.replace(".onnx", ".engine"))); return r.infer
    if kind.startswith("ov:"):
        import openvino as ov
        core = ov.Core(); m = core.read_model(onnx_path)
        if not m.inputs[0].get_partial_shape().is_static: m.reshape({m.inputs[0].get_any_name(): list(inputs_for(cur_model[0])[0][0].shape)})
        req = core.compile_model(m, kind[3:]).create_infer_request()
        no = len(m.outputs)
        def f(inp): req.infer({0: inp}); return [req.get_output_tensor(i).data for i in range(no)]
        return f
    raise ValueError(kind)
FILES = {"r50": ("resnet50.onnx", "head_", "manifest.json"), "vgg": ("vgg19.onnx", "vhead_", "vgg_manifest.json"),
         "r152": ("resnet152.onnx", None, None), "mnv3": ("mobilenetv3l.onnx", "mhead_", "mnv3_manifest.json"),
         "effb0": ("efficientnetb0.onnx", "ehead_", "effb0_manifest.json"), "deits": ("deit_s.onnx", "dhead_", "deits_manifest.json"),
         "dqn": ("dqn_pong.onnx", "qhead_", "dqn_manifest.json"), "yolov8n": ("yolov8n.onnx", "ynhead_", "yolov8n_manifest.json"),
         "yolov8s": ("yolov8s.onnx", "yshead_", "yolov8s_manifest.json"), "seg": ("deeplabv3mnv3.onnx", "shead_", "seg_manifest.json")}
WCUTS = {"local": "encoder.onnx", "cut0": None, "cut1_mel": None, "cut2_half": "head_cut2_half.onnx", "cut3_enc": "encoder.onnx"}
def placements(model):
    if model in WHISPER:
        d = os.path.join(a.wdir, WHISPER[model]); want = list(WCUTS) if a.placements == "auto" else a.placements.split(",")
        return [p for p in want if p in WCUTS and (WCUTS[p] is None or os.path.exists(os.path.join(d, WCUTS[p])))]
    if a.placements != "auto": return [p for p in a.placements.split(",") if p in ("local", "cut0") or os.path.exists(FILES[model][1] + p + ".onnx")]
    full, pfx, mf = FILES[model]; out = ["local"] if os.path.exists(full) else []
    out.append("cut0")
    if pfx and os.path.exists(mf): out += [c for c in json.load(open(mf)) if not c.startswith("_") and os.path.exists(pfx + c + ".onnx")]
    return out
def encode(t, codec):
    """Tensor -> (header spec, payload). Decoded by load_server.decode_tensor."""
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
RUN = {}
def runner(path):
    if path not in RUN: RUN[path] = make_runner(path)
    return RUN[path]
steps = {}; IO = [0, 0]                                 # bytes sent / received by the data path in the current window
def whisper_step(model, pl):
    """Local: mel + encoder (client backend) + greedy decoder; remote: the cut's tensor goes to the server, tokens come back."""
    import whisper_rt as W
    d = os.path.join(a.wdir, WHISPER[model]); filt = np.load(os.path.join(d, "mel_filters.npy")); det = W.Detok(os.path.join(d, "vocab.json"))
    refs = json.load(open(os.path.join(a.wdir, "audio16.json"))); aud, _, cur = inputs_for(model)
    head = make_runner(os.path.join(d, WCUTS[pl])) if WCUTS[pl] else None
    dec = W.Decoder(d, a.wdec if a.wdec != "auto" else ("ov:CPU" if a.backend.startswith("ov:") else "ort"), threads=a.threads) if pl == "local" else None
    cc = [None if pl == "local" else conn()]; key = model + ":" + pl
    def st():
        i = cur[0] % len(aud); cur[0] += 1; x = aud[i]
        if pl == "cut0": t = x[None]
        else:
            mel = W.log_mel(x, filt); t = mel if head is None else np.ascontiguousarray(head(mel)[0], np.float32)
        if dec is not None: toks = dec.greedy(t)
        else:
            hdr = {"key": key, "tensors": [{"shape": list(t.shape), "nbytes": t.nbytes, "dtype": str(t.dtype)}]}; p = t.tobytes()
            try: r = rpc(cc[0], hdr, p)
            except OSError:
                try: cc[0].close()
                except OSError: pass
                cc[0] = conn(); r = rpc(cc[0], hdr, p)
            if "error" in r: raise RuntimeError("server: %s" % r["error"])
            IO[0] += len(p); IO[1] += len(r["_logits"]); toks = [int(v) for v in r["_outs"][0].reshape(-1) if v >= 0]
        we, nw = W.word_errors(refs[i], det(toks)); WERC[0] += we; WERC[1] += nw; WERC[2] += len(toks)
    return st
def get_step(model, pl, codec="fp32"):
    cur_model[0] = model; k = (model, pl, codec)
    if k in steps: return steps[k]
    if model in WHISPER:
        steps[k] = whisper_step(model, pl); return steps[k]
    if pl == "local":
        f = make_runner(FILES[model][0]); pp = post_for(model) or (lambda o: o)
        st = lambda: score(pp(f(next_x()))[0])
    else:
        cc = [conn()]; key = model + ":" + pl
        g = (lambda: [next_x()]) if pl == "cut0" else (lambda f=runner(FILES[model][1] + pl + ".onnx"): f(next_x()))
        def st():
            enc = [encode(t, codec) for t in g()]; p = b"".join(e[1] for e in enc)
            hdr = {"key": key, "tensors": [e[0] for e in enc]}
            try: r = rpc(cc[0], hdr, p)
            except OSError:                 # the server drops a connection idle > 600 s: reconnect (happens in the warm-up calls)
                try: cc[0].close()
                except OSError: pass
                cc[0] = conn(); r = rpc(cc[0], hdr, p)
            if "error" in r: raise RuntimeError("server: %s" % r["error"])
            IO[0] += len(p); IO[1] += len(r["_logits"])
            score(r["_outs"][0])
    steps[k] = st; return st

# ---- meters
if a.pre: print("pre:", sh(a.pre).returncode, flush=True)   # before the sensor probe (e.g. chmod RAPL)
class FakeMeter:
    idn = "Fake,GPM-8213,DRY,0"
    def configure(self, **k): return {"dry": 1}
    def integ_stop(self): pass
    def integ_reset(self): pass
    def integ_start(self): pass
    def integ_state(self): return "RUN"
    def close(self): pass
    def values(self): t = time.perf_counter(); return {"U": 230.0, "I": 0.05, "P": 10.0, "WH": t * 10 / 3600, "TIME": t}
    def read(self): return time.perf_counter(), {}
    def delta(self, s0, s1):
        dt = s1[0] - s0[0]; return dt, {"wh_J": 10 * dt, "wh_J_aligned": 10 * dt, "wh_W": 10.0, "wh_dT": dt, "p_J": 10 * dt, "p_mean_W": 10.0}
CM, SM = (FakeMeter(), FakeMeter()) if a.dry else (gpm8213.Meter(a.cm), gpm8213.Meter(a.sm))
res = {"args": vars(a), "iface": IF, "shape": a.shape, "host": socket.gethostname(), "backend": a.backend, "n_inputs": len(X),
       "client_meter": {"idn": CM.idn, "config": CM.configure(current_range=a.cr)},
       "server_meter": {"idn": SM.idn, "config": SM.configure(current_range=a.sr)}, "runs": [], "bg_windows": []}
def start_integ(m):
    """Start the integrator and check that it accumulates (TIME and WH advance): the GPM-8213 can freeze if START
    arrives too soon after a range change."""
    for attempt in range(4):
        m.integ_stop(); m.integ_reset(); time.sleep(1.0); m.integ_start(); time.sleep(2.5)
        v1 = m.values(); time.sleep(1.5); v2 = m.values()
        ok = all(isinstance(v.get(k), float) for v in (v1, v2) for k in ("WH", "TIME")) and v2["TIME"] >= 1 and v2["WH"] > v1["WH"]
        print("integrator %s attempt %d: %s TIME=%s WH=%s -> %s" % (m.idn.split(",")[2], attempt, m.integ_state(), v2.get("TIME"), v2.get("WH"), "ok" if ok else "frozen"), flush=True)
        if ok: return
    raise RuntimeError("integrator of %s does not accumulate" % m.idn)
time.sleep(1.5)
for m in (CM, SM): start_integ(m)
SENS = client_sensor(); print("client sensor domains:", list(SENS.doms), flush=True)
ctrl = conn()

def bracket_begin():
    crpc({"cmd": "ebegin"}); return CM.read(), SM.read(), SENS.read(), time.perf_counter()
def bracket_end(b, n):
    t1 = time.perf_counter(); e1 = SENS.read(); c1 = CM.read(); s1 = SM.read(); srv = crpc({"cmd": "eend"})
    c0, s0, e0, t0 = b; dt = t1 - t0
    _, cJ = CM.delta(c0, c1); _, sJ = SM.delta(s0, s1); _, eJ = SENS.delta(e0, e1)
    raw = {"client_wall_J_raw": cJ["wh_J"], "server_wall_J_raw": sJ["wh_J"], "client_wall_dT": cJ.get("wh_dT"), "server_wall_dT": sJ.get("wh_dT")}
    for J in (cJ, sJ):                      # use the second-aligned integrator energy when available
        if "wh_J_aligned" in J: J["wh_J"] = J["wh_J_aligned"]
    r = {"n": n, "dt": dt, "client_wall_J": cJ["wh_J"], "client_wall_W": cJ["wh_J"] / dt, "client_wall_W_sampled": cJ["p_mean_W"],
         "server_wall_J": sJ["wh_J"], "server_wall_W": sJ["wh_J"] / dt, "server_wall_W_sampled": sJ["p_mean_W"],
         "client_sensor_J": eJ, "server_sensor_J": srv.get("J", {}), "server_dt": srv.get("dt"), "server_served": srv.get("served"),
         "server_batch_hist": srv.get("batch_hist"), "bg_sent": srv.get("bg_sent"), "bg_dropped": srv.get("bg_dropped"), **raw}
    if n:
        r.update({"client_wall_J_per_inf": cJ["wh_J"] / n, "server_wall_J_per_inf": sJ["wh_J"] / n,
                  "system_wall_J_per_inf": (cJ["wh_J"] + sJ["wh_J"]) / n,
                  "client_sensor_J_per_inf": {k: v / n for k, v in eJ.items()},
                  "server_sensor_J_per_inf": {k: v / n for k, v in srv.get("J", {}).items()}})
    return r
def pct(v, q): return float(np.percentile(v, q)) if v else float("nan")

def bg_baseline(rep, bg):
    """Background-only window (no client traffic) of max(5 s, T/2): server wall W and sensor W."""
    b = bracket_begin(); time.sleep(max(5.0, a.T / 2)); w = bracket_end(b, 0); w.update({"rep": rep, "bg": bg}); res["bg_windows"].append(w)
    return w["server_wall_W"], sum(w["server_sensor_J"].values()) / w["dt"]
def run_window(st, fps):
    """Back-to-back (fps None) or open loop at fps with frame dropping; latency = completion - frame arrival."""
    for _ in range(3): st()
    time.sleep(a.settle)
    T = a.T if fps is None else max(a.T, a.min_frames / fps)
    lat = []; dropped = 0; correct[0] = 0; IO[0] = IO[1] = 0; WERC[:] = [0, 0, 0]
    inputs_for(cur_model[0])[2][0] = 0                  # every window starts from the same input: top-1 comparable across placements
    b = bracket_begin(); t0 = time.perf_counter()
    if fps is None:
        while True:                                     # at least T, and at least min-frames frames unless that exceeds T-max
            el = time.perf_counter() - t0
            if el >= T and (len(lat) >= a.min_frames or el >= a.T_max): break
            s = time.perf_counter(); st(); lat.append(time.perf_counter() - s)
    else:
        per = 1.0 / fps; k = 0
        while True:
            arr = t0 + k * per
            if arr - t0 >= T: break
            now = time.perf_counter()
            if now < arr: time.sleep(arr - now)
            st(); done = time.perf_counter(); lat.append(done - arr)
            k_next = int((done - t0) / per) + 1          # frames that arrived while busy are dropped
            dropped += max(0, k_next - k - 1); k = k_next
        rem = t0 + T - time.perf_counter()
        if rem > 0: time.sleep(rem)                     # the window always lasts T: idle tail included
    r = bracket_end(b, len(lat))
    r.update({"fps": fps or "max", "T": T if fps else r["dt"], "ms": 1e3 * (r["dt"] / max(len(lat), 1)) if fps is None else 1e3 * float(np.mean(lat)) if lat else float("nan"),
              "lat_ms_p50": 1e3 * pct(lat, 50), "lat_ms_p95": 1e3 * pct(lat, 95), "lat_ms_p99": 1e3 * pct(lat, 99), "dropped": dropped, "bytes_up_per_inf": IO[0] / max(len(lat), 1), "bytes_down_per_inf": IO[1] / max(len(lat), 1), "top1": correct[0] / len(lat) if (inputs_for(cur_model[0])[1] is not None and lat) else None,
              "deadline_miss": (sum(1 for l in lat if l > 1.0 / fps) / len(lat)) if fps and lat else None})
    if WERC[1]: r.update({"wer": WERC[0] / WERC[1], "tokens_per_inf": WERC[2] / max(len(lat), 1)})
    return r

try:
    net_clear(); crpc({"cmd": "netem", "ms": 0}); res["app_rtt_ms_base"] = app_rtt(); time.sleep(a.settle)
    b = bracket_begin(); time.sleep(a.idle); res["idle"] = bracket_end(b, 0)
    print("idle: client wall %.2f W, server wall %.2f W, client sensor %s" % (res["idle"]["client_wall_W"], res["idle"]["server_wall_W"],
          {k: round(v / res["idle"]["dt"], 2) for k, v in res["idle"]["client_sensor_J"].items()}), flush=True)
    only = set(a.only.split(",")) if a.only else None
    models = a.models.split(","); bgs = [float(x) for x in a.bg.split(",")]
    bands = [None if s == "native" else int(s) for s in a.bands.split(",")]
    fpss = [None if s == "max" else float(s) for s in a.fps.split(",")]
    for m in models: print("placements %s: %s" % (m, placements(m)), flush=True)
    for rep in range(a.reps):
        for bg in bgs:
            crpc({"cmd": "bg", "key": a.bg_key, "rate": bg})
            if bg > 0: time.sleep(a.settle + 2)
            for bw in bands:
              net_set(bw); tag = "native" if bw is None else "%dM" % bw
              for ne in a.netem.split(","):
                nms, nloss = netem_set(ne); rtt = app_rtt()
                if len(a.netem.split(",")) > 1: print("netem %s: +%g ms, loss %g%%, app RTT %.2f ms" % (ne, nms, nloss, rtt), flush=True)
                for model in models:
                    for pl in placements(model):
                        if pl == "local" and (bw is not None or bg > 0 or nms or nloss): continue
                        if only is not None and "%s:%s:%s" % (model, tag, pl) not in only: continue
                        if a.lowmem:
                            steps.clear(); RUN.clear(); import gc; gc.collect()
                        cods = ["fp32"] if pl in ("local", "cut0") or model in WHISPER else a.codecs.split(",")
                        for codec, fps in [(c, f) for c in cods for f in fpss]:
                            try:
                                pre = bg_baseline(rep, bg) if bg > 0 else None
                                r = run_window(get_step(model, pl, codec), fps)
                                post = bg_baseline(rep, bg) if bg > 0 else None
                            except Exception as e:
                                print("ERR rep%d %s %s %s fps=%s: %r" % (rep, tag, model, pl, fps, e), flush=True); continue
                            r.update({"rep": rep, "bg": bg, "bw": tag, "netem_ms": nms, "netem_loss": nloss, "app_rtt_ms": rtt, "model": model, "placement": pl, "codec": codec})
                            if pre and r["n"]:      # baseline = mean of the background-only windows right before and after
                                bgW = (pre[0] + post[0]) / 2; bgS = (pre[1] + post[1]) / 2
                                r.update({"bg_wall_W_pre": pre[0], "bg_wall_W_post": post[0], "bg_sensor_W_pre": pre[1], "bg_sensor_W_post": post[1]})
                                r["server_wall_incr_J_per_inf"] = (r["server_wall_J"] - bgW * r["dt"]) / r["n"]
                                r["server_sensor_incr_J_per_inf"] = (sum(r["server_sensor_J"].values()) - bgS * r["dt"]) / r["n"]
                            res["runs"].append(r)
                            cs = sum(r["client_sensor_J_per_inf"].get(k, 0) for k in ("package-0", "VDD_IN"))
                            ss = sum(r["server_sensor_J_per_inf"].values())
                            inc = (" incr %.3f" % r["server_wall_incr_J_per_inf"]) if "server_wall_incr_J_per_inf" in r else ""
                            print(("+%gms " % nms if nms else "") + ("loss%g " % nloss if nloss else "") + "rep%d bg%-4g %-6s %-4s %-10s fps=%-4s %7.1f ms p95 %7.1f | client wall %7.3f J (%5.1f W) sens %6.3f | server wall %7.3f J (%5.1f W) sens %6.3f%s | sys wall %7.3f" % (
                                rep, bg, tag, model, pl if codec == "fp32" else pl + "/" + codec, r["fps"], r["ms"], r["lat_ms_p95"], r["client_wall_J_per_inf"], r["client_wall_W"], cs,
                                r["server_wall_J_per_inf"], r["server_wall_W"], ss, inc, r["client_wall_J_per_inf"] if pl == "local" else r["system_wall_J_per_inf"]) + (" | WER %.3f, %.0f tok" % (r["wer"], r["tokens_per_inf"]) if "wer" in r else ""), flush=True)
                            json.dump(res, open(a.out, "w"), indent=1)
            crpc({"cmd": "bg", "rate": 0})
finally:
    try: net_clear()
    except Exception: pass
    try: crpc({"cmd": "bg", "rate": 0}); crpc({"cmd": "netem", "ms": 0})
    except Exception: pass
    for m in (CM, SM):
        try: m.integ_stop(); m.close()
        except Exception: pass
    if a.post: print("post:", sh(a.post).returncode, flush=True)
json.dump(res, open(a.out, "w"), indent=1); print("DONE", flush=True)
