"""Client-side measurement window for a held-out client (Celeron / Pi): runs one placement back-to-back for T
seconds against load_server.py and prints per-inference latency, client RAPL energy (if readable) and server
energy (ebegin/eend). Placements: local | cut0 | cut6_gap (head on CPU with ONNX Runtime).
Usage: python client_window.py <srv> <port> <placement> <T> [threads]"""
import onnxruntime as ort, numpy as np, time, sys, glob, socket, json
SRV, PORT, PL, T = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]); TH = int(sys.argv[5]) if len(sys.argv) > 5 else 4
doms = {}
for d in glob.glob("/sys/class/powercap/intel-rapl:*") + glob.glob("/sys/class/powercap/intel-rapl:*/intel-rapl:*:*"):
    try: doms[open(d + "/name").read().strip()] = (d + "/energy_uj", int(open(d + "/max_energy_range_uj").read()))
    except Exception: pass
def rd(): return {k: int(open(p).read()) for k, (p, _) in doms.items()}
so = ort.SessionOptions(); so.intra_op_num_threads = TH
x = np.random.default_rng(42).standard_normal((1, 3, 224, 224), dtype=np.float32)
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
    if "t_srv_ms" in r: recvn(c, int.from_bytes(recvn(c, 4), "big"))
    return r
if PL == "local":
    s = ort.InferenceSession("resnet50.onnx", so, providers=["CPUExecutionProvider"]); name = s.get_inputs()[0].name
    step = lambda: s.run(None, {name: x})
else:
    c = socket.create_connection((SRV, PORT), timeout=600); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if PL == "cut0":
        get = lambda: x
    else:
        h = ort.InferenceSession("head_" + PL + ".onnx", so, providers=["CPUExecutionProvider"]); hn = h.get_inputs()[0].name
        get = lambda: h.run(None, {hn: x})[0].astype(np.float32)
    key = "r50:" + PL
    def step():
        inter = np.ascontiguousarray(get()); p = inter.tobytes()
        rpc(c, {"key": key, "shape": list(inter.shape), "nbytes": len(p)}, p)
for _ in range(3): step()
if PL != "local": rpc(c, {"cmd": "ebegin"})
e0 = rd(); t0 = time.perf_counter(); n = 0
while time.perf_counter() - t0 < T: step(); n += 1
dt = time.perf_counter() - t0; e1 = rd()
srv = rpc(c, {"cmd": "eend"}) if PL != "local" else {"J": {}, "dt": dt}
J = {k: ((e1[k] - e0[k]) % doms[k][1]) / 1e6 for k in doms}
print(json.dumps({"placement": PL, "n": n, "dt": dt, "ms": dt / n * 1e3, "client_J": {k: v / n for k, v in J.items()},
                  "server_J": {k: v / n for k, v in srv["J"].items()}, "server_dt": srv.get("dt")}))
