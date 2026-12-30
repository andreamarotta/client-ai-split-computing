"""Median over reps of every (model, bw, netem, bg, fps, placement) window of a twometer_matrix.py JSON. Usage: python3 summarize.py tm_*.json"""
import json, sys, statistics as st
def key(x): return (x.get("model", "r50"), x["bw"], "%s/%s" % (x.get("netem_ms", 0), x.get("netem_loss", 0)), x.get("bg", 0), x.get("fps", "max"), x["placement"])
def med(v): return st.median(v) if v else float("nan")
for f in sys.argv[1:]:
    r = json.load(open(f)); runs = r["runs"]; idle = r.get("idle") or r["runs"][0].get("idle")
    print("== %s  client=%s backend=%s server=%s shape=%s" % (f, r["host"], r["backend"], r["args"]["srv"], r.get("shape", "client")))
    print("idle: client wall %.2f W | server wall %.2f W, server sensors %.1f W" % (idle["client_wall_W"], idle["server_wall_W"],
          sum(idle["server_sensor_J"].values()) / idle["dt"]))
    print("%-5s %-7s %-6s %-4s %-4s %-9s %8s %4s %5s | %9s %9s %6s | %9s %9s %6s | %9s %9s" % ("model", "bw", "netem", "bg", "fps", "place", "ms/inf", "reps", "top1", "cl wall J", "cl sens J", "cl W", "srv wall J", "srv sens J", "srv W", "sys wall J", "sys sens J"))
    keys = []
    for x in runs:
        k = key(x)
        if k not in keys: keys.append(k)
    for k in keys:
        xs = [x for x in runs if key(x) == k]
        cs = [sum(v for d, v in x["client_sensor_J_per_inf"].items() if d in ("package-0", "VDD_IN")) for x in xs]
        ss = [sum(x["server_sensor_J_per_inf"].values()) for x in xs]
        cw = [x["client_wall_J_per_inf"] for x in xs]; sw = [x["server_wall_J_per_inf"] for x in xs]
        local = k[-1] == "local"   # local inference: the server is not involved, its energy is not attributed
        sysw = med(cw) if local else med([a + b for a, b in zip(cw, sw)])
        syss = med(cs) if local else med([a + b for a, b in zip(cs, ss)])
        print("%-5s %-7s %-6s %-4s %-4s %-9s %8.1f %4d %5.3f | %9.3f %9.3f %6.1f | %9.3f %9.3f %6.1f | %9.3f %9.3f" % (*[str(v) for v in k], med([x["ms"] for x in xs]), len(xs), med([x.get("top1") or 0 for x in xs]), med(cw), med(cs),
              med([x["client_wall_W"] for x in xs]), med(sw), med(ss), med([x["server_wall_W"] for x in xs]), sysw, syss))
    print()
