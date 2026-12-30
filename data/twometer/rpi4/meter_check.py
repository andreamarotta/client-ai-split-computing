"""Gate before a round: the client meter must see this machine. Idle 6 s, all cores busy 10 s, idle again; P must rise."""
import sys, time, multiprocessing as mp
from gpm8213 import Meter
def spin(t):
    e = time.time() + t
    while time.time() < e: pass
def mean_p(m, t):
    v = []; e = time.time() + t
    while time.time() < e: v.append(m.values()["P"]); time.sleep(0.5)
    return sum(v) / len(v)
host = sys.argv[1] if len(sys.argv) > 1 else "192.0.2.3"; need = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
m = Meter(host); p0 = mean_p(m, 6)
ps = [mp.Process(target=spin, args=(12,)) for _ in range(mp.cpu_count())]; [p.start() for p in ps]
time.sleep(2); p1 = mean_p(m, 8); [p.join() for p in ps]; time.sleep(2); p2 = mean_p(m, 6)
ok = p1 - (p0 + p2) / 2 > need
m.close()
print("meter %s: idle %.2f W, busy %.2f W, idle %.2f W -> %s" % (host, p0, p1, p2, "OK" if ok else "NOT THIS MACHINE?"))
sys.exit(0 if ok else 1)
