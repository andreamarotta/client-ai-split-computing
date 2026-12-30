"""Load generator for campaign A: drives load_server.py with N concurrent connections and brackets each
condition with an energy window on the server. Run it on a host that is NOT the metered client.

Closed loop (--clients N): each connection sends the next request as soon as the reply arrives.
Open loop   (--rate R):   total arrival rate R req/s, Poisson, spread over --clients connections.

Example:  python load_gen.py --srv 192.0.2.4 --port 6010 --key r50:cut0 --shape 1 3 224 224 \
              --clients 1 2 4 8 16 32 --window 10 --out results_load_r50_cut0.json
"""
import argparse, json, socket, threading, time, random
import numpy as np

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
    if "error" in r: raise RuntimeError(r["error"])
    if "t_srv_ms" in r: recvn(c, int.from_bytes(recvn(c, 4), "big"))   # logits
    return r
def connect(a):
    c = socket.create_connection((a.srv, a.port), timeout=600)
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); return c

WALL = None                      # optional GW Instek GPM-8213 at the server's wall socket (--wall HOST)
def wall_begin():
    if WALL is None: return None
    WALL.integ_reset(); time.sleep(0.4); WALL.integ_start(); return WALL.read()
def wall_end(s0):
    if WALL is None: return {}
    s1 = WALL.read(); WALL.integ_stop(); dt, J = WALL.delta(s0, s1)
    return {"wall_dt": dt, "wall_J_total": J["wh_J"], "wall_J_sampled": J["p_J"], "wall_W_mean": J["p_mean_W"]}

def run_condition(a, nclients, rate):
    x = np.random.default_rng(42).standard_normal(a.shape, dtype=np.float32)
    payload = x.tobytes(); hdr = {"key": a.key, "shape": list(x.shape), "nbytes": len(payload)}
    conns = [connect(a) for _ in range(nclients)]
    for c in conns: rpc(c, hdr, payload)                               # warm-up, one per connection
    ctrl = connect(a)
    lat = []; lock = threading.Lock(); stop = threading.Event(); sent = [0]
    def client(c):
        rng = random.Random(id(c)); mine = []; nxt = time.perf_counter()
        while not stop.is_set():
            if rate:                                   # open loop: Poisson arrivals independent of service time
                nxt += rng.expovariate(rate / nclients)
                d = nxt - time.perf_counter()
                if d > 0: time.sleep(d)
            t0 = time.perf_counter(); rpc(c, hdr, payload); mine.append(time.perf_counter() - t0)
        with lock: lat.extend(mine)
    th = [threading.Thread(target=client, args=(c,), daemon=True) for c in conns]
    for t in th: t.start()
    time.sleep(a.ramp)
    w0 = wall_begin(); rpc(ctrl, {"cmd": "ebegin"}); t0 = time.perf_counter(); time.sleep(a.window)
    r = rpc(ctrl, {"cmd": "eend"}); dt = time.perf_counter() - t0; w = wall_end(w0)
    stop.set()
    for t in th: t.join(timeout=30)
    for c in conns + [ctrl]: c.close()
    lat = np.array(sorted(lat)) * 1e3
    srv = r["served"]; J = r["J"]
    res = {"clients": nclients, "rate_target": rate, "window_s": r["dt"], "served": srv,
           "rate_served": srv / r["dt"], "busy_frac": r["busy_s"] / r["dt"], "batch_hist": r["batch_hist"],
           "server_J_total": J, "server_J_per_inf": {k: v / max(srv, 1) for k, v in J.items()},
           "lat_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                      "p99": float(np.percentile(lat, 99)), "mean": float(lat.mean()), "n": int(len(lat))}}
    if w: res.update(w); res["wall_J_per_inf"] = w["wall_J_total"] / max(srv, 1)
    per = res["server_J_per_inf"]
    print("clients=%2d rate=%s -> served %.1f req/s, busy %.0f%%, p50 %.1f ms, p99 %.1f ms, server %s mJ/inf" % (
        nclients, rate or "closed", res["rate_served"], res["busy_frac"] * 100, res["lat_ms"]["p50"], res["lat_ms"]["p99"],
        {k: round(v * 1e3, 1) for k, v in per.items() if k in ("gpu", "package-0", "psys", "VDD_IN")})
        + (", wall %.0f mJ/inf (%.1f W)" % (res["wall_J_per_inf"] * 1e3, w["wall_W_mean"]) if w else ""), flush=True)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--srv", required=True); ap.add_argument("--port", type=int, default=6010)
    ap.add_argument("--key", required=True, help="model:cut served by load_server, e.g. r50:cut0")
    ap.add_argument("--shape", type=int, nargs="+", default=[1, 3, 224, 224], help="payload tensor shape")
    ap.add_argument("--clients", type=int, nargs="+", default=[1])
    ap.add_argument("--rate", type=float, nargs="*", default=[], help="open-loop total req/s (one run per value); empty = closed loop")
    ap.add_argument("--window", type=float, default=10.0); ap.add_argument("--ramp", type=float, default=2.0)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--out", default="results_load.json")
    ap.add_argument("--wall", default=None, help="GPM-8213 host at the server's wall socket (integrator per window)")
    ap.add_argument("--wall-range", type=float, default=5.0, help="fixed current range [A] for the wall meter")
    a = ap.parse_args()
    out = {"args": vars(a), "runs": []}
    if a.wall:
        import gpm8213; WALL = gpm8213.Meter(a.wall)
        out["wall_meter"] = {"idn": WALL.idn, "config": WALL.configure(current_range=a.wall_range)}; time.sleep(2)
        print("wall meter:", WALL.idn, out["wall_meter"]["config"], flush=True)
    ctrl = connect(a); w0 = wall_begin(); idle0 = rpc(ctrl, {"cmd": "ebegin"}); time.sleep(a.window); idle = rpc(ctrl, {"cmd": "eend"}); w = wall_end(w0); ctrl.close()
    out["idle_server_W"] = {k: v / idle["dt"] for k, v in idle["J"].items()}
    if w: out["idle_server_W"]["wall"] = w["wall_W_mean"]; out["idle_wall"] = w
    print("idle server W:", {k: round(v, 1) for k, v in out["idle_server_W"].items()}, flush=True)
    conds = [(n, r) for n in a.clients for r in (a.rate or [None])]
    for rep in range(a.reps):
        for n, r in conds:
            try: out["runs"].append(dict(run_condition(a, n, r), rep=rep))
            except Exception as e: print("ERR clients=%d rate=%s: %s" % (n, r, str(e)[:120]), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
    print("FINE", flush=True)
