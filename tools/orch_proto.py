"""Prototype of the load-aware orchestration (paper, Section IV) on the physical testbed.

Roles (one file, deployed on every host; numpy only, plus the inference backend on the clients):
  orchestrator  on the edge, next to load_server.py: Algorithm 1. Every request of every client is notified with its
                saving s on a warm edge; the reply says whether to offload (savings rate of the last --win seconds
                above the hold power --dP). Same wire framing as load_server (4-byte length + JSON).
  agent         on a client: replays a request trace (times, virtual client ids) and places every request with one
                policy: local | offload | client | static | aware. Offloaded requests are REAL (the input goes to
                load_server, key --key). Local requests are executed for real when they belong to the physical device
                (trace flag real=1) and only counted (virtual) when they belong to the other devices that this host
                stands for in the emulated scenarios; their energy is taken from the measured profile.
  stubedge      test only: answers the load_server data protocol after --ms milliseconds, no model.
The run controller is orch_run.py. Nothing here talks to the wall meters."""
import argparse, json, os, socket, sys, threading, time, queue, collections
import numpy as np


def recvn(c, n):
    b = bytearray()
    while len(b) < n:
        d = c.recv(min(1 << 20, n - len(b)))
        if not d: raise ConnectionError
        b += d
    return bytes(b)
def send(c, obj, payload=b""):
    h = json.dumps(obj).encode(); c.sendall(len(h).to_bytes(4, "big") + h + payload)
def recv(c):
    return json.loads(recvn(c, int.from_bytes(recvn(c, 4), "big")))
def connect(host, port, timeout=600):
    c = socket.create_connection((host, port), timeout=timeout); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); return c


# ------------------------------------------------------------------------------------------------ orchestrator
class Orchestrator:
    def __init__(self, dP, win):
        self.dP, self.win = dP, win; self.lock = threading.Lock(); self.reset()
    def reset(self):
        with getattr(self, "lock", threading.Lock()):
            self.hist = collections.deque(); self.rsum = 0.0; self.n = 0; self.n_off = 0; self.t_first = None
            self.trace = []                                            # (t, R) every 100 decisions, for the log
    def decide(self, s):
        now = time.monotonic()
        with self.lock:
            if self.t_first is None: self.t_first = now
            self.hist.append((now, s)); self.rsum += s
            while self.hist and self.hist[0][0] < now - self.win: self.rsum -= self.hist.popleft()[1]
            R = self.rsum / self.win; off = bool(s > 0 and R > self.dP)
            self.n += 1; self.n_off += off
            if self.n % 100 == 1: self.trace.append((round(now - self.t_first, 2), round(R, 2)))
            return off, R
    def handle(self, c):
        try:
            while True:
                h = recv(c); cmd = h.get("cmd", "decide")
                if cmd == "decide":
                    off, R = self.decide(float(h["s"])); send(c, {"off": int(off), "R": R})
                elif cmd == "config":
                    with self.lock: self.dP = float(h.get("dP", self.dP)); self.win = float(h.get("win", self.win))
                    self.reset(); send(c, {"ok": 1, "dP": self.dP, "win": self.win})
                elif cmd == "stats":
                    with self.lock: send(c, {"n": self.n, "n_off": self.n_off, "R": self.rsum / self.win, "dP": self.dP, "win": self.win, "trace": self.trace[-2000:]})
                elif cmd == "quit": os._exit(0)
        except (ConnectionError, socket.timeout, OSError): pass
        finally: c.close()
    def serve(self, port):
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0", port)); s.listen(256)
        print("ORCH READY on %d dP=%.1f W win=%.0f s" % (port, self.dP, self.win), flush=True)
        while True:
            c, _ = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.handle, args=(c,), daemon=True).start()


# ------------------------------------------------------------------------------------------------ stub edge (tests)
def stubedge(port, ms):
    def handle(c):
        try:
            while True:
                h = recv(c)
                if h.get("cmd") in ("ebegin",): send(c, {"ok": 1}); continue
                if h.get("cmd") == "eend": send(c, {"dt": 0.0, "J": {}, "served": 0}); continue
                for t in h.get("tensors", []): recvn(c, t["nbytes"])
                time.sleep(ms / 1e3); blob = np.zeros(1000, np.float32).tobytes()
                send(c, {"t_srv_ms": ms, "outs": [{"shape": [1, 1000], "dtype": "float32"}]}, len(blob).to_bytes(4, "big") + blob)
        except (ConnectionError, OSError): pass
        finally: c.close()
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0", port)); s.listen(256)
    print("STUB EDGE on", port, flush=True)
    while True:
        c, _ = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); threading.Thread(target=handle, args=(c,), daemon=True).start()


# ------------------------------------------------------------------------------------------------ agent
def make_runner(a, x):
    """Local inference of the whole model on this client: ort (CPU), trt (Jetson), ov:DEVICE (AI PC), stub:MS."""
    k = a.backend
    if k.startswith("stub"):
        ms = float(k.split(":")[1]) if ":" in k else 100.0
        return lambda inp: time.sleep(ms / 1e3)
    if k == "ort":
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
        s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
        return lambda inp: s.run(None, {n: inp})
    if k == "trt":
        from trt_common import build_or_load, MultiRunner
        return MultiRunner(build_or_load(a.model, a.model.replace(".onnx", ".engine"))).infer
    if k.startswith("ov:"):
        import openvino as ov
        core = ov.Core(); m = core.read_model(a.model)
        if not m.inputs[0].get_partial_shape().is_static: m.reshape({m.inputs[0].get_any_name(): list(x.shape)})
        req = core.compile_model(m, k[3:]).create_infer_request()
        return lambda inp: req.infer({0: inp})
    raise ValueError(k)


def rapl():
    """Package energy counter of an x86 client (None when not readable): (path, max range)."""
    p = "/sys/class/powercap/intel-rapl:0/energy_uj"
    try: int(open(p).read()); return p, int(open(p.replace("energy_uj", "max_energy_range_uj")).read())
    except Exception: return None


def agent(a):
    tr = json.load(open(a.trace)); ev = tr["events"]; prof = tr["profile"]; pol = a.policy
    x = np.load(a.inputs).astype(np.float32)[:1] if a.inputs else np.random.default_rng(42).standard_normal((1, 3, 224, 224), dtype=np.float32)
    x = np.ascontiguousarray(x); payload = x.tobytes()
    hdr = {"key": a.key, "tensors": [{"shape": list(x.shape), "nbytes": x.nbytes, "dtype": "float32"}]}
    run = make_runner(a, x)
    for _ in range(3): run(x)                                              # warm-up outside the scenario
    recs = [None] * len(ev); lock = threading.Lock()
    # local executions: one at a time, as on the physical device
    lq = queue.Queue()
    def local_worker():
        while True:
            k, t_arr = lq.get(); run(x)
            recs[k]["lat_ms"] = (time.time() - t_arr) * 1e3
    threading.Thread(target=local_worker, daemon=True).start()
    # offloaded requests: a pool of connections to the edge
    oq = queue.Queue()
    def off_worker():
        c = connect(a.srv, a.port)
        while True:
            k, t_arr = oq.get()
            try:
                send(c, hdr, payload); r = recv(c); recvn(c, int.from_bytes(recvn(c, 4), "big"))
                recs[k]["lat_ms"] = (time.time() - t_arr) * 1e3; recs[k]["t_srv_ms"] = r.get("t_srv_ms")
            except Exception as e:
                recs[k]["err"] = repr(e)
                try: c.close()
                except OSError: pass
                c = connect(a.srv, a.port)
    if pol != "local":
        for _ in range(a.conns): threading.Thread(target=off_worker, daemon=True).start()
        c0 = connect(a.srv, a.port); send(c0, hdr, payload); recv(c0); recvn(c0, int.from_bytes(recvn(c0, 4), "big")); c0.close()   # warm path
    oc = None
    if pol == "aware":
        h, p = a.orch.split(":"); oc = connect(h, int(p))
    fixed = {"local": 0, "offload": 1, "client": int(prof["client_choice"] != "local"), "static": int(prof["static_choice"] != "local")}
    rp = rapl(); e0 = int(open(rp[0]).read()) if rp else None; cpu0 = time.process_time()
    start = a.start_at if a.start_at else time.time() + 1.0
    late = 0.0
    for k, (t, vid, real) in enumerate(ev):
        d = start + t - time.time()
        if d > 0: time.sleep(d)
        else: late = max(late, -d)
        t_arr = time.time(); rtt = None
        if pol == "aware":
            t1 = time.perf_counter(); send(oc, {"cmd": "decide", "s": prof["sav"], "cid": vid}); off = recv(oc)["off"]; rtt = (time.perf_counter() - t1) * 1e3
        else: off = fixed[pol]
        recs[k] = {"t": t, "vid": vid, "off": int(off), "real": int(bool(off) or bool(real)), "orch_ms": rtt}
        if off: oq.put((k, t_arr))
        elif real: lq.put((k, t_arr))
        else: recs[k]["lat_ms"] = prof["t_loc"] * 1e3                      # virtual device: local time from the profile
    end = start + tr["duration"]; time.sleep(max(0.0, end - time.time()))
    t_wait = time.time()
    while (not lq.empty() or not oq.empty() or any(r is not None and "lat_ms" not in r and "err" not in r for r in recs)) and time.time() - t_wait < 60: time.sleep(0.2)
    e1 = int(open(rp[0]).read()) if rp else None
    out = {"cls": a.cls, "policy": pol, "host": socket.gethostname(), "start": start, "duration": tr["duration"], "n": len(ev),
           "n_off": sum(r["off"] for r in recs if r), "n_real_local": sum(1 for r in recs if r and not r["off"] and r["real"]),
           "n_virtual_local": sum(1 for r in recs if r and not r["off"] and not r["real"]), "errors": sum(1 for r in recs if r and "err" in r),
           "late_s_max": late, "agent_cpu_s": time.process_time() - cpu0,
           "rapl_J": (((e1 - e0) % rp[1]) / 1e6) if rp else None, "rapl_dt": time.time() - start, "recs": recs}
    json.dump(out, open(a.out, "w")); print("agent %s %s: n=%d off=%d real-local=%d virtual-local=%d errors=%d late=%.3f s" % (
        a.cls, pol, out["n"], out["n_off"], out["n_real_local"], out["n_virtual_local"], out["errors"], late), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="role", required=True)
    o = sub.add_parser("orchestrator"); o.add_argument("--port", type=int, default=6020); o.add_argument("--dP", type=float, required=True); o.add_argument("--win", type=float, default=30.0)
    s = sub.add_parser("stubedge"); s.add_argument("--port", type=int, default=6010); s.add_argument("--ms", type=float, default=5.0)
    g = sub.add_parser("agent")
    g.add_argument("--cls", required=True); g.add_argument("--trace", required=True); g.add_argument("--policy", required=True, choices=["local", "offload", "client", "static", "aware"])
    g.add_argument("--srv", required=True); g.add_argument("--port", type=int, default=6010); g.add_argument("--orch", default=None, help="host:port of the orchestrator (policy aware)")
    g.add_argument("--key", default="r50:cut0"); g.add_argument("--backend", default="ort"); g.add_argument("--model", default="resnet50.onnx"); g.add_argument("--threads", type=int, default=4)
    g.add_argument("--inputs", default=None); g.add_argument("--conns", type=int, default=8); g.add_argument("--start-at", type=float, default=None); g.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.role == "orchestrator": Orchestrator(a.dP, a.win).serve(a.port)
    elif a.role == "stubedge": stubedge(a.port, a.ms)
    else: agent(a)
