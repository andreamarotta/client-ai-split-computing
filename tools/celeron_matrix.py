"""Held-out client matrix (run ON the client, e.g. the Celeron): placements x bandwidths, each window bracketed
by the GPM-8213 wall meter (integrator) and by the client's RAPL + the server's meter (via client_window.py).
Usage: python celeron_matrix.py <srv> <port> <iface> <out.json> [T] [reps]"""
import sys, json, time, subprocess, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpm8213
SRV, PORT, IF, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
T = float(sys.argv[5]) if len(sys.argv) > 5 else 20.0; REPS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
BANDS = [None, 20, 5]; PLACEMENTS = ["local", "cut0", "cut6_gap"]
PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "bin", "python")
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
def net_clear(): sh("sudo -n tc qdisc del dev %s root 2>/dev/null" % IF)
def net_set(bw):
    net_clear()
    if bw is None: return
    sh(("sudo -n tc qdisc add dev {i} root handle 1: htb default 30 && sudo -n tc class add dev {i} parent 1: classid 1:30 htb rate 10gbit && "
        "sudo -n tc class add dev {i} parent 1: classid 1:10 htb rate {b}mbit ceil {b}mbit && "
        "sudo -n tc filter add dev {i} protocol ip parent 1: prio 1 u32 match ip dport {p} 0xffff flowid 1:10").format(i=IF, b=bw, p=PORT))
m = gpm8213.Meter("192.0.2.1"); print(m.idn, flush=True); print("meter config:", m.configure(current_range=0.2), flush=True); time.sleep(3)
def wall_window(cmd):
    m.integ_reset(); time.sleep(0.4); m.integ_start(); s0 = m.read()
    r = sh(cmd); s1 = m.read(); m.integ_stop(); dt, J = m.delta(s0, s1)
    return dt, J, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "", r.stderr[-300:]
res = {"T": T, "reps": REPS, "runs": []}
m.integ_reset(); time.sleep(0.4); m.integ_start(); s0 = m.read(); time.sleep(20); s1 = m.read(); m.integ_stop(); dt, J = m.delta(s0, s1)
res["idle_wall_W"] = J["wh_J"] / dt; print("idle wall: %.2f W" % res["idle_wall_W"], flush=True)
try:
    for rep in range(REPS):
        for bw in BANDS:
            net_set(bw); time.sleep(2); tag = "native" if bw is None else "%dM" % bw
            for pl in PLACEMENTS:
                if pl == "local" and bw is not None: continue
                dt, J, out, err = wall_window("cd %s && %s client_window.py %s %d %s %g 4" % (os.path.dirname(os.path.abspath(__file__)), PY, SRV, PORT, pl, T))
                try: c = json.loads(out)
                except Exception: print("ERR %s %s: %s %s" % (tag, pl, out[:100], err[:200]), flush=True); continue
                run = {"rep": rep, "bw": tag, "placement": pl, "wall_dt": dt, "wall_J_total": J["wh_J"], "wall_W": J["wh_J"] / dt,
                       "wall_J_per_inf": J["wh_J"] / c["n"], **c}
                res["runs"].append(run)
                print("rep%d %-6s %-8s %6.1f ms  wall %6.3f J/inf (%.1f W)  pkg %6.3f J/inf  srv gpu %6.3f pkg %6.3f J/inf" % (
                    rep, tag, pl, c["ms"], run["wall_J_per_inf"], run["wall_W"], c["client_J"].get("package-0", 0),
                    c["server_J"].get("gpu", 0), c["server_J"].get("package-0", 0)), flush=True)
                json.dump(res, open(OUT, "w"), indent=1)
finally:
    net_clear()
print("DONE", flush=True)
