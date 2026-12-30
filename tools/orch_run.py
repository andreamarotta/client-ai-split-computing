"""Run controller of the orchestration prototype (orch_proto.py). Runs on the Mac (or on the lab conductor host).

For every scenario and policy it: writes one request trace per client class (same generator and seeds as the
simulator, data/twometer/policy_ext.py, gigabit uplinks), copies the traces to the clients, resets the orchestrator,
takes an idle window of the edge, starts the agents at a common instant, brackets the run with an energy window of the
edge (load_server ebegin/eend: CPU package and GPU sensors; plus the wall meters when --wall-edge / --wall-client give
their addresses), collects the per-request records, and waits for the edge to cool down (longer than the GPU hold).

Each client class is one physical host. With n_per = 1 every request is executed for real (real scenarios); with
n_per > 1 the host stands for n_per devices of its class: offloaded requests are real, the local requests of the
devices other than the physical one are counted and priced from the measured profile (emulated scenarios).

Offloading means full offload (cut0), the placement that wins in 106 of the 113 cases of the campaign; the profile of
each class (local and cut0 energy above idle, cycle times, saving on a warm edge) comes from the campaign medians.

Usage:  python orch_run.py --config orch_hosts.json --edge rtx4090 --plan real --out ../data/prototype/run1.json
        python orch_run.py --selftest          (everything on localhost with stubs, no lab host touched)"""
import argparse, json, os, subprocess, sys, time, socket, tempfile, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); TW = os.path.join(HERE, "..", "data", "twometer")
sys.path.insert(0, TW); sys.path.insert(0, HERE)
import orch_proto as OP

PLANS = {   # name: list of (label, n_per, per-client rate [req/s], bursty, duration [s])
    # real: one device per class, every request executed; rates that the slowest client can sustain locally
    "real": [("real_sparse", 1, 0.02, False, 600), ("real_slow", 1, 0.2, False, 600), ("real_fast", 1, 1.5, False, 600)],
    # emulated: each host stands for 50 devices of its class at <= 1 req/s each (aggregate 20, 60 and 200 req/s with four classes)
    "emul": [("emul_20", 50, 0.1, False, 600), ("emul_60", 50, 0.3, False, 600), ("emul_200", 50, 1.0, False, 600), ("emul_60_bursty", 50, 0.3, True, 720)],
    "selftest": [("st_sparse", 1, 0.5, False, 20), ("st_dense", 50, 1.0, False, 40)],
}
POLICIES = ["local", "client", "static", "aware"]


def profiles(edge, classes):
    """Per class: local and full-offload (cut0) cost at the native uplink, from the campaign medians (ResNet-50)."""
    import policy_sim as PS
    e = PS.P[edge]["e"]; dP = PS.P[edge]["dP"]; out = {}
    for h in classes:
        o = {x[0]: x for x in PS.options(h, edge, "r50", "native")}; loc, off = o["local"], o["cut0"]
        out[h] = {"E_loc": loc[2], "t_loc": loc[1], "E_cl_off": off[2], "t_off": off[1], "G_t": off[4], "e": e,
                  "sav": max(0.0, loc[2] - (off[2] + e * off[4])),
                  "client_choice": "cut0" if off[2] < loc[2] else "local", "static_choice": "cut0" if off[3] < loc[3] else "local"}
    return out, dP, e


def traces(classes, n_per, rate, bursty, duration, seed, prof):
    """Same event generator as the simulator; the first device of each class is the physical one (real = 1)."""
    import numpy as np
    rng = np.random.default_rng(seed); ev = {h: [] for h in classes}; vid = 0
    for h in classes:
        for j in range(n_per):
            t = rng.exponential(1 / rate)
            while t < duration:
                if (not bursty) or (int(t // 60) % 4 == 0): ev[h].append((float(t), vid, int(j == 0)))
                t += rng.exponential(1 / (rate * (4 if bursty else 1)))
            vid += 1
    return {h: {"events": sorted(ev[h]), "duration": duration, "profile": prof[h]} for h in classes}


def sh(host, cmd, bg=False, **kw):
    """Run a command on a host (ssh alias) or locally (host None)."""
    full = ["bash", "-lc", cmd] if host is None else ["ssh", "-o", "BatchMode=yes", host, cmd]
    if bg: return subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    return subprocess.run(full, capture_output=True, text=True, **kw)
def put(host, src, dst):
    if host is None: subprocess.run(["cp", src, os.path.expanduser(dst)], check=True)
    else: subprocess.run(["scp", "-q", src, "%s:%s" % (host, dst)], check=True)
def get(host, src, dst):
    if host is None: subprocess.run(["cp", os.path.expanduser(src), dst], check=True)
    else: subprocess.run(["scp", "-q", "%s:%s" % (host, src), dst], check=True)


def rpc(addr, obj):
    c = OP.connect(addr[0], addr[1], timeout=30)
    try: OP.send(c, obj); return OP.recv(c)
    finally: c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "orch_hosts.json")); ap.add_argument("--edge", default="rtx4090")
    ap.add_argument("--plan", default="real"); ap.add_argument("--policies", default=",".join(POLICIES)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default=None, help="comma-separated scenario labels"); ap.add_argument("--idle", type=float, default=30.0)
    ap.add_argument("--cool", type=float, default=25.0, help="wait after each run, longer than the GPU hold")
    ap.add_argument("--lead", type=float, default=45.0, help="seconds between launching the agents and the first request (model load and warm-up, then the edge cools down)")
    ap.add_argument("--wall-edge", default=None); ap.add_argument("--wall-client", default=None, help="GPM-8213 addresses (not used when absent)")
    ap.add_argument("--margin", type=float, default=20.0, help="the energy window ends this long after the last request (longer than the GPU hold)")
    ap.add_argument("--out", default=None); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        cfg = {"edge": {"selftest": {"ssh": None, "addr": "127.0.0.1", "port": 6110, "orch_port": 6120, "dir": HERE, "python": sys.executable}},
               "clients": {h: {"ssh": None, "dir": HERE, "python": sys.executable, "backend": "stub:%d" % ms, "model": "-", "threads": 1, "conns": 8}
                           for h, ms in (("cel", 141), ("pi", 364), ("jet", 2))}}
        a.plan, a.lead, a.idle, a.cool, a.margin, edge_name, sim_edge = "selftest", 4.0, 2.0, 2.0, 3.0, "selftest", "rtx4090"
        a.out = a.out or os.path.join(tempfile.gettempdir(), "orch_selftest.json")
    else:
        cfg = json.load(open(a.config)); edge_name = sim_edge = a.edge
    E = cfg["edge"][edge_name]; classes = list(cfg["clients"]); prof, dP, e = profiles(sim_edge, classes)
    data = (E["addr"], E["port"]); orch = (E["addr"], E["orch_port"]); procs = []
    if a.selftest:
        procs.append(sh(None, "cd %s && %s orch_proto.py stubedge --port %d --ms 5" % (HERE, sys.executable, E["port"]), bg=True))
    procs.append(sh(E["ssh"], "cd %s && %s orch_proto.py orchestrator --port %d --dP %.2f --win 30" % (E["dir"], E["python"], E["orch_port"], dP), bg=True))
    time.sleep(3.0 if a.selftest else 6.0)
    wall = {}
    if a.wall_edge or a.wall_client:
        import gpm8213
        for k, addr in (("edge", a.wall_edge), ("client", a.wall_client)):
            if addr: wall[k] = gpm8213.Meter(addr)
    def window_begin():
        c = OP.connect(*data, timeout=30); OP.send(c, {"cmd": "ebegin"}); OP.recv(c)
        return c, time.time(), {k: m.read() for k, m in wall.items()}
    def window_end(w):
        c, t0, w0 = w; OP.send(c, {"cmd": "eend"}); r = OP.recv(c); c.close()
        out = {"dt": time.time() - t0, "sensor_dt": r.get("dt"), "sensor_J": r.get("J", {}), "served": r.get("served"), "batch_hist": r.get("batch_hist")}
        for k, m in wall.items():
            _, J = m.delta(w0[k], m.read()); out["wall_%s_J" % k] = J.get("wh_J_aligned", J.get("wh_J")); out["wall_%s_W_sampled" % k] = J.get("p_mean_W")
        return out
    clock = {}
    for h, C in cfg["clients"].items():
        if C["ssh"]: r = sh(C["ssh"], "date +%s.%N"); clock[h] = float(r.stdout.strip()) - time.time() if r.returncode == 0 else None
    res = {"edge": edge_name, "dP": dP, "e": e, "profiles": prof, "clock_offset_s": clock, "seed": a.seed, "runs": [], "config": cfg, "started": time.time()}
    tmp = tempfile.mkdtemp(prefix="orch_")
    try:
        for label, n_per, rate, bursty, dur in PLANS[a.plan]:
            if a.only and label not in a.only.split(","): continue
            tr = traces(classes, n_per, rate, bursty, dur, a.seed, prof)
            for h in classes:
                f = os.path.join(tmp, "trace_%s.json" % h); json.dump(tr[h], open(f, "w")); put(cfg["clients"][h]["ssh"], f, os.path.join(cfg["clients"][h]["dir"], "orch_trace_%s.json" % h))
            for pol in a.policies.split(","):
                rpc(orch, {"cmd": "config", "dP": dP, "win": 30.0})
                w = window_begin(); time.sleep(a.idle); idle = window_end(w)
                t0 = time.time() + a.lead; ag = {}
                for h in classes:
                    C = cfg["clients"][h]
                    cmd = ("cd %s && %s orch_proto.py agent --cls %s --trace orch_trace_%s.json --policy %s --srv %s --port %d --orch %s:%d --backend %s --model %s "
                           "--threads %d --conns %d --start-at %.3f --out orch_res_%s.json %s") % (C["dir"], C["python"], h, h, pol, E["addr"], E["port"], E["addr"], E["orch_port"],
                           shlex.quote(C["backend"]), C["model"], C["threads"], C["conns"], t0, h, ("--inputs " + C["inputs"]) if C.get("inputs") else "")
                    ag[h] = sh(C["ssh"], cmd, bg=True)
                time.sleep(max(0.0, t0 - time.time())); w = window_begin()
                time.sleep(dur + a.margin); run = window_end(w)                 # the holds of the last requests end within the window
                logs = {h: p.communicate(timeout=120)[0][-400:] for h, p in ag.items()}
                st = rpc(orch, {"cmd": "stats"}); agents = {}
                for h in classes:
                    f = os.path.join(tmp, "res_%s_%s_%s.json" % (label, pol, h))
                    try: get(cfg["clients"][h]["ssh"], os.path.join(cfg["clients"][h]["dir"], "orch_res_%s.json" % h), f); agents[h] = json.load(open(f))
                    except Exception as ex: agents[h] = {"error": repr(ex), "log": logs[h]}
                res["runs"].append({"label": label, "policy": pol, "n_per": n_per, "rate": rate, "bursty": bursty, "duration": dur, "t0": t0,
                                    "idle": idle, "window": run, "orch": st, "agents": agents, "logs": logs})
                n = sum(x.get("n", 0) for x in agents.values()); off = sum(x.get("n_off", 0) for x in agents.values())
                print("%-16s %-7s requests %6d offloaded %6d | edge sensors %s J in %.0f s (idle %s J in %.0f s)" % (
                    label, pol, n, off, {k: round(v) for k, v in run["sensor_J"].items()}, run["dt"], {k: round(v) for k, v in idle["sensor_J"].items()}, idle["dt"]), flush=True)
                if a.out: json.dump(res, open(a.out, "w"))
                time.sleep(a.cool)
    finally:
        try: rpc(orch, {"cmd": "quit"})
        except Exception: pass
        for p in procs:
            try: p.terminate()
            except Exception: pass
        for m in wall.values(): m.close()
    if a.out: json.dump(res, open(a.out, "w")); print("written", a.out)


if __name__ == "__main__":
    main()
