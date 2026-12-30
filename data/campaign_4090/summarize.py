"""Summarise campaign A JSONs (load_gen.py output): mean over reps per condition."""
import json, glob, sys, statistics as st
from collections import defaultdict
files = sys.argv[1:] or sorted(glob.glob("results_4090/*.json"))
for f in files:
    d = json.load(open(f)); key = d["args"]["key"]
    idle = d.get("idle_server_W", {})
    print("\n== %s  key=%s  idle: pkg %.1f W, gpu %.1f W, wall %.1f W" % (f, key, idle.get("package-0", 0), idle.get("gpu", 0), idle.get("wall", float("nan"))))
    print("%7s %8s %9s %7s %8s %8s %9s %9s %8s %8s %7s" % ("clients", "rate_tgt", "served/s", "busy", "p50_ms", "p99_ms", "gpu_mJ", "cpu_mJ", "srv_W", "wall_mJ", "wall_W"))
    cells = defaultdict(list)
    for r in d["runs"]: cells[(r["clients"], r["rate_target"])].append(r)
    for (n, rate), rs in sorted(cells.items(), key=lambda kv: (kv[0][1] or 0, kv[0][0])):
        m = lambda f_: st.mean(f_(r) for r in rs)
        gpu = m(lambda r: r["server_J_per_inf"]["gpu"]) * 1e3; cpu = m(lambda r: r["server_J_per_inf"].get("package-0", 0)) * 1e3
        served = m(lambda r: r["rate_served"])
        wall = m(lambda r: r.get("wall_J_per_inf", float("nan"))) * 1e3; wallW = m(lambda r: r.get("wall_W_mean", float("nan")))
        print("%7d %8s %9.1f %6.0f%% %8.1f %8.1f %9.1f %9.1f %8.1f %8.0f %7.1f" % (n, rate or "closed", served, m(lambda r: r["busy_frac"]) * 100,
              m(lambda r: r["lat_ms"]["p50"]), m(lambda r: r["lat_ms"]["p99"]), gpu, cpu, (gpu + cpu) / 1e3 * served, wall, wallW))
