"""Multi-client inference server with dynamic batching (campaign A: edge energy vs load).

Same wire protocol as the August servers (4-byte big-endian length + JSON header + raw fp32 payload),
but: many concurrent connections, requests queued and executed in batches of up to --max-batch collected
within --max-delay-ms, ONNX Runtime CUDA EP (or TensorRT EP) on the edge, RAPL + NVML metering.
Control commands (any connection): {"cmd":"ebegin"} / {"cmd":"eend"} bracket an energy window and return
per-domain joules plus the number of inferences served and the batch-size histogram inside the window.
{"cmd":"stats"} returns the live counters, {"cmd":"quit"} stops the server.

Whisper (--whisper dir:key): the request carries audio/mel/hidden/encoder output and the reply is the int32 token list.
Usage (on a6000):   python load_server.py --port 6010 --models r50:resnet50.onnx vgg:vgg19.onnx \
                     --tails manifest.json:r50:tail_ vgg_manifest.json:vgg:vtail_ --max-batch 32 --max-delay-ms 2
"""
import argparse, json, os, socket, sys, threading, time, queue, collections, zlib
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from energy_meter import Meter
from postproc import post_for

def decode_tensor(raw, t):
    """Wire tensor -> array. Codecs (campaign C, twometer --codecs): "z" = zlib-compressed payload; "q" = {"lo", "scale"}
    asymmetric per-tensor uint8 quantization, dequantized to float32; float16 is widened to float32 (the tails are fp32).
    Other dtypes (fp32, Whisper int16 audio, ...) pass through unchanged."""
    if t.get("z"): raw = zlib.decompress(raw)
    x = np.frombuffer(raw, dtype=np.dtype(t.get("dtype", "float32"))).reshape(t["shape"])
    q = t.get("q")
    if q: return x.astype(np.float32) * np.float32(q["scale"]) + np.float32(q["lo"])
    if x.dtype == np.float16: return x.astype(np.float32)
    return x

def make_dynamic_batch(path):
    """Return a path to a copy of the model whose batch dimension is symbolic (needed for batching)."""
    import onnx
    m = onnx.load(path)
    changed = False
    for vi in list(m.graph.input) + list(m.graph.output):
        d = vi.type.tensor_type.shape.dim
        if len(d) and d[0].HasField("dim_value") and d[0].dim_value == 1:
            d[0].dim_param = "N"; changed = True
    if not changed: return path
    # drop stale shape inference on intermediate tensors
    del m.graph.value_info[:]
    out = path[:-5] + "_dyn.onnx"
    onnx.save(m, out)
    return out


def shape_ingress(peer, mbit, burst_s=0.5):
    """{"cmd":"shape","mbit":M} polices the uplink from the calling host to M Mbit/s on this server's ingress
    (mbit null/0 clears it). Needs NOPASSWD sudo for tc. Used for clients whose kernel lacks htb (Jetson)."""
    import subprocess
    run = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
    dev = run("ip route get %s | grep -oP 'dev \\K\\S+'" % peer).stdout.strip()
    run("sudo -n tc qdisc del dev %s ingress 2>/dev/null" % dev)
    if not mbit: return {"ok": 1, "dev": dev, "mbit": None}
    burst = max(64000, int(mbit * 1e6 / 8 * burst_s))
    r = run("sudo -n tc qdisc add dev {d} handle ffff: ingress && sudo -n tc filter add dev {d} parent ffff: protocol ip prio 1 "
            "u32 match ip src {ip}/32 police rate {m}mbit burst {b} drop flowid :1".format(d=dev, ip=peer, m=mbit, b=burst))
    return {"ok": int(r.returncode == 0), "dev": dev, "mbit": mbit, "burst": burst, "err": r.stderr[-300:]}

def netem_egress(peer, ms, loss=0.0, rate=None):
    """{"cmd":"netem","ms":D,"loss":L} adds D ms of delay (and L % loss) to this server's packets towards the
    calling host (replies and ACKs), i.e. +D ms of RTT for that client only; ms 0 and loss 0 clear it. A prio qdisc
    keeps every other flow on the default bands; only the filtered host goes through the netem band 1:4."""
    import subprocess
    run = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
    dev = run("ip route get %s | grep -oP 'dev \\K\\S+'" % peer).stdout.strip()
    run("sudo -n tc qdisc del dev %s root 2>/dev/null" % dev)
    if not ms and not loss and not rate: return {"ok": 1, "dev": dev, "ms": 0, "loss": 0, "rate": None}
    spec = "delay %gms" % ms + (" loss %g%%" % loss if loss else "") + (" rate %gmbit" % rate if rate else "")   # rate: downlink limit
    r = run(("sudo -n tc qdisc add dev {d} root handle 1: prio bands 4 priomap 1 2 2 2 1 2 0 0 1 1 1 1 1 1 1 1 && "
             "sudo -n tc qdisc add dev {d} parent 1:4 handle 40: netem {s} limit 10000 && "
             "sudo -n tc filter add dev {d} parent 1:0 protocol ip prio 1 u32 match ip dst {ip}/32 flowid 1:4").format(d=dev, s=spec, ip=peer))
    return {"ok": int(r.returncode == 0), "dev": dev, "ms": ms, "loss": loss, "rate": rate, "err": r.stderr[-300:]}

class Model:
    """One ORT session per power-of-two batch size: on the CUDA provider every change of input shape costs
    ~35 ms of re-planning (measured on the A6000), so each batch size keeps its own session instead."""
    def __init__(self, key, path, providers, max_batch, prewarm=True):
        self.key = key
        self.path = make_dynamic_batch(path)
        self.providers = providers
        self.sess = {}
        self.q = queue.Queue()
        self.shape = None
        b = 1
        while b <= (max_batch if prewarm else 1):          # without prewarm, batch>1 sessions are built on first use
            self.session(b); b *= 2
    def session(self, b):
        if b not in self.sess:
            so = ort.SessionOptions(); so.log_severity_level = 3
            s = ort.InferenceSession(self.path, so, providers=self.providers)
            self.sess[b] = (s, [i.name for i in s.get_inputs()])
            if self.shape is None:
                self.shapes = [[d if isinstance(d, int) else 1 for d in i.shape] for i in s.get_inputs()]; self.shape = self.shapes[0]
            s.run(None, {n: np.zeros([b] + sh[1:], dtype=np.float32) for n, sh in zip(self.sess[b][1], self.shapes)})   # warm-up
        return self.sess[b]
    def run(self, xs):
        """xs: one list of input arrays per request; returns the list of output arrays (batch first, n rows)."""
        n = len(xs); m = 1 << (n - 1).bit_length()
        if m > n: xs = xs + [xs[-1]] * (m - n)
        s, inames = self.session(m)
        feed = {nm: (np.concatenate([x[j] for x in xs], axis=0) if m > 1 else xs[0][j]) for j, nm in enumerate(inames)}
        return [o[:n] for o in s.run(None, feed)]

class Server:
    def __init__(self, a):
        prov = [("TensorrtExecutionProvider", {"trt_fp16_enable": True}), "CUDAExecutionProvider", "CPUExecutionProvider"] if a.trt \
               else [("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC",
                                                 "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
        self.models = {}
        for spec in a.models:                      # key:path  -> whole model, served as "<key>:cut0"
            k, p = spec.split(":")
            if a.keys and k + ":cut0" not in a.keys: continue
            self.models[k + ":cut0"] = Model(k + ":cut0", p, prov, a.max_batch, not a.prewarm or k + ":cut0" in a.prewarm)
        for spec in a.tails:                       # manifest:key:prefix -> one tail per cut
            mf, k, pfx = spec.split(":")
            for cut in [c for c in json.load(open(mf)) if not c.startswith("_")]:
                if a.keys and k + ":" + cut not in a.keys: continue
                self.models[k + ":" + cut] = Model(k + ":" + cut, pfx + cut + ".onnx", prov, a.max_batch, not a.prewarm or k + ":" + cut in a.prewarm)
        if a.whisper:                              # dir:key -> key:cut0 (audio), key:cut1_mel, key:cut2_half, key:cut3_enc (see whisper_rt.py)
            from whisper_rt import WhisperServe
            wprov = [("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
            for spec in a.whisper:
                d, k = spec.rsplit(":", 1)
                for cut in ["cut0"] + list(json.load(open(os.path.join(d, "manifest.json")))):
                    if a.keys and k + ":" + cut not in a.keys: continue
                    self.models[k + ":" + cut] = WhisperServe(k + ":" + cut, d, wprov)
        print("providers:", next(iter(self.models.values())).session(1)[0].get_providers()[0], "sessions per model:",
              len(next(iter(self.models.values())).sess), flush=True)
        self.max_batch, self.max_delay = a.max_batch, a.max_delay_ms / 1e3
        self.meter = Meter()
        print("meter domains:", sorted(self.meter.doms), flush=True)
        self.lock = threading.Lock()
        self.served = 0; self.hist = collections.Counter(); self.busy_s = 0.0
        self.esnap = None; self.served0 = 0; self.hist0 = collections.Counter(); self.busy0 = 0.0
        for m in self.models.values():
            threading.Thread(target=self.worker, args=(m,), daemon=True).start()
    # ---- batching worker, one per model
    def worker(self, m):
        while True:
            first = m.q.get(); items = [first]
            deadline = time.perf_counter() + self.max_delay
            while len(items) < self.max_batch:
                rem = deadline - time.perf_counter()
                if rem <= 0 and self.max_delay > 0: break
                try: items.append(m.q.get_nowait() if rem <= 0 else m.q.get(timeout=rem))   # delay 0: greedy, take what is queued
                except queue.Empty: break
            t0 = time.perf_counter()
            try:
                out = m.run([it[0] for it in items])
                for i, (x, ev, box) in enumerate(items): box["out"] = [o[i:i + 1] for o in out]; ev.set()
            except Exception as e:
                for x, ev, box in items: box["err"] = str(e); ev.set()
            dt = time.perf_counter() - t0
            with self.lock:
                self.served += len(items); self.hist[len(items)] += 1; self.busy_s += dt
    # ---- internal background load: stands for the other tenants of the edge (no network in the loop)
    def background(self, key, rate):
        old = getattr(self, "bg_run", None)
        if old is not None: old["stop"] = True
        self.bg_run = None
        if rate <= 0 or key not in self.models: return {"ok": int(rate <= 0), "rate": 0, "key": key}
        st = {"stop": False, "sent": 0, "dropped": 0}; self.bg_run = st; m = self.models[key]
        x = [np.random.default_rng(7).standard_normal(sh, dtype=np.float32) for sh in m.shapes]
        def loop():
            rng = np.random.default_rng(); nxt = time.perf_counter()
            while not st["stop"]:
                nxt += rng.exponential(1.0 / rate); d = nxt - time.perf_counter()
                if d > 0: time.sleep(d)
                if m.q.qsize() > 2000: st["dropped"] += 1; continue
                m.q.put((x, threading.Event(), {})); st["sent"] += 1
        threading.Thread(target=loop, daemon=True).start()
        return {"ok": 1, "rate": rate, "key": key}
    # ---- per-connection handler
    def handle(self, c):
        c.settimeout(600)
        def recvn(n):
            b = bytearray()
            while len(b) < n:
                d = c.recv(min(1 << 20, n - len(b)))
                if not d: raise ConnectionError
                b += d
            return bytes(b)
        def send(obj, payload=b""):
            r = json.dumps(obj).encode(); c.sendall(len(r).to_bytes(4, "big") + r + payload)
        try:
            while True:
                h = json.loads(recvn(int.from_bytes(recvn(4), "big")))
                cmd = h.get("cmd", "infer")
                if cmd == "quit": os._exit(0)
                elif cmd == "ebegin":
                    with self.lock:
                        self.esnap = self.meter.read(); self.served0 = self.served
                        self.hist0 = collections.Counter(self.hist); self.busy0 = self.busy_s
                    send({"ok": 1})
                elif cmd == "eend":
                    with self.lock:
                        dt, J = self.meter.delta(self.esnap, self.meter.read())
                        n = self.served - self.served0; hist = self.hist - self.hist0; busy = self.busy_s - self.busy0
                    bg = getattr(self, "bg_run", None)
                    send({"dt": dt, "J": J, "served": n, "batch_hist": dict(hist), "busy_s": busy,
                          "bg_sent": bg["sent"] if bg else 0, "bg_dropped": bg["dropped"] if bg else 0})
                elif cmd == "shape":               # ingress policing of the caller's traffic (clients without htb, e.g. Jetson)
                    send(shape_ingress(c.getpeername()[0], h.get("mbit"), h.get("burst_s", 0.5)))
                elif cmd == "netem":
                    send(netem_egress(c.getpeername()[0], float(h.get("ms", 0)), float(h.get("loss", 0)), h.get("rate")))
                elif cmd == "bg":                  # internal open-loop Poisson background load on one key (rate 0 stops)
                    send(self.background(h.get("key", "r50:cut0"), float(h.get("rate", 0))))
                elif cmd == "stats":
                    with self.lock: send({"served": self.served, "batch_hist": dict(self.hist), "busy_s": self.busy_s})
                else:
                    specs = h.get("tensors") or [{"shape": h["shape"], "nbytes": h["nbytes"]}]   # old clients: one fp32 tensor
                    x = [decode_tensor(recvn(t["nbytes"]), t) for t in specs]
                    ev = threading.Event(); box = {}
                    t0 = time.perf_counter()
                    self.models[h["key"]].q.put((x, ev, box)); ev.wait()
                    if "err" in box: send({"error": box["err"]}); continue
                    outs = box["out"]; pp = post_for(h["key"])
                    if pp: outs = pp(outs)
                    outs = [np.ascontiguousarray(o) for o in outs]
                    blob = b"".join(o.tobytes() for o in outs)
                    send({"t_srv_ms": (time.perf_counter() - t0) * 1e3, "outs": [{"shape": list(o.shape), "dtype": str(o.dtype)} for o in outs]},
                         len(blob).to_bytes(4, "big") + blob)
        except (ConnectionError, socket.timeout):
            pass
        except Exception as e:
            print("handler error:", repr(e), flush=True)
        finally:
            c.close()
    def serve(self, port):
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port)); s.listen(128)
        print("READY on", port, "models:", sorted(self.models), flush=True)
        while True:
            c, _ = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.handle, args=(c,), daemon=True).start()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=6010)
    ap.add_argument("--models", nargs="*", default=[], help="key:path of whole models (served as key:cut0)")
    ap.add_argument("--tails", nargs="*", default=[], help="manifest.json:key:prefix (one tail per cut)")
    ap.add_argument("--whisper", nargs="*", default=[], help="dir:key of Whisper models exported by export_whisper.py (greedy decoding on the server)")
    ap.add_argument("--keys", nargs="*", default=[], help="serve only these model:cut keys (default: all)")
    ap.add_argument("--max-batch", type=int, default=1)
    ap.add_argument("--max-delay-ms", type=float, default=0.0)
    ap.add_argument("--prewarm", nargs="*", default=[], help="build every batch session only for these keys (default: all keys)")
    ap.add_argument("--trt", action="store_true", help="use the TensorRT execution provider (fp16)")
    Server(ap.parse_args()).serve(ap.parse_args().port)
