"""Campaign G, both servers: per workload and band, wall energy per inference (CV, Whisper) or per request (LLM/VLM),
median over repetitions, for local execution and for the best offloaded split, on the four clients.

Views:
  sys   system wall energy = (client wall J + server wall J) / n, as in rtx4090_series_summary.py. Charges the server's idle
        power to local requests too (66-100 W on rtx4090, 46-60 W on a6000), which penalises slow local clients.
  sys0  system energy with the server at its true idle during local windows: local = (client wall J + server idle W *
        dt) / n; offloaded as in sys. Removes the drift seen on both servers: after offload windows the GPU stays in a
        high power state, so "local" windows read ~100 W at the server wall instead of 46-66 W (reps 1-2).
  incr  incremental energy: local = client wall J / n (the server would idle anyway); offloaded = (client wall J +
        server wall J - server idle W * dt) / n, with the idle server power measured at the start of each block.

Corrections (rtx4090 series only): Jetson block 1 uses the 0.5 A re-measured windows (tm_jet_rtx4090_b1_cr05.json); the AI PC
block 5 adds the re-measured windows (tm_ai_rtx4090_b5_rr.json). Both series: windows with a broken client integrator
(|integrator - sampled| > 15 % + 0.3 W, or < 1 W; CV only, not Whisper) use the 5 Hz sampled client power.

Usage: python3 series_summary.py [rtx4090|a6000] [sys|sys0|incr]     (default: a6000 sys)
       python3 series_summary.py compare [sys|sys0|incr]       (winner flips between the two servers)"""
import json, statistics as st, collections, os, sys
B = os.path.dirname(os.path.abspath(__file__)) + '/'
CLIENTS = ['cel', 'pi', 'jet', 'ai']
NAMES = {'cel': 'Celeron N5105', 'pi': 'Pi 4', 'jet': 'Jetson Orin Nano', 'ai': 'AI PC 288V (NPU)'}
BLOCKS = ['b1', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9']
BANDS = ['native', '20M', '5M', '1M']


def path(srv, cl, b):
    if srv == 'rtx4090':
        if cl == 'cel':
            return 'celeron/tm_cel_rtx4090_%s_%s.json' % ('r2' if b in ('b1', 'b4') else 'r3', b)
        return {'pi': 'rpi4/tm_pi_rtx4090_%s.json', 'jet': 'jetson/tm_jet_rtx4090_%s.json', 'ai': 'aipc/tm_ai_rtx4090_%s.json'}[cl] % b
    return {'cel': 'celeron/tm_cel_a6000_%s.json', 'pi': 'rpi4/tm_pi_a6000_%s.json', 'jet': 'jetson/tm_jet_a6000_%s.json',
            'ai': 'aipc/tm_ai_a6000_%s.json'}[cl] % b


EXTRA = {'rtx4090': {'jet': {'b1': ('jetson/tm_jet_rtx4090_b1_cr05.json', 'replace')},
                  'ai': {'b5': ('aipc/tm_ai_rtx4090_b5_rr.json', 'add')}}}


def client_J(r):
    w, ws = r.get('client_wall_W'), r.get('client_wall_W_sampled')
    if ws is not None and r['model'] not in ('wt', 'wb') and (w < 1 or abs(w - ws) > 0.15 * ws + 0.3):
        return ws * r['dt']
    return r['client_wall_J']


def energy(r, idle_W, view):
    n = r['n'] or 1
    c = client_J(r)
    local = r['placement'] == 'local'
    if view == 'sys' or (view == 'sys0' and not local):
        return (c + r['server_wall_J']) / n
    if view == 'sys0':
        return (c + idle_W * r['dt']) / n
    if local:
        return c / n
    return (c + r['server_wall_J'] - idle_W * r['dt']) / n


def keep(r):
    if 'tokens_out' not in r and r.get('fps', 'max') != 'max':
        return False
    return r.get('netem_ms', 0) in (0, None) and r.get('bg', 0) in (0, None)


def runs(f):
    d = json.load(open(B + f))
    return d['runs'], d['idle']['server_wall_W']


def load(srv, cl, b, view):
    agg = collections.defaultdict(list)
    rr, idle = runs(path(srv, cl, b))
    for r in rr:
        if keep(r):
            agg[(r['model'], r['bw'], r['placement'])].append((energy(r, idle, view), r.get('e2e_ms', r.get('ms'))))
    ex = EXTRA.get(srv, {}).get(cl, {}).get(b)
    if ex:
        new = collections.defaultdict(list)
        rr, idle = runs(ex[0])
        for r in rr:
            if keep(r):
                new[(r['model'], r['bw'], r['placement'])].append((energy(r, idle, view), r.get('ms')))
        for k, v in new.items():
            agg[k] = v if ex[1] == 'replace' else agg[k] + v
    return {k: (st.median(e for e, _ in v), st.median(t for _, t in v)) for k, v in agg.items()}


def best(D, m, bw):
    """(local J, best offloaded J, best split name) or None."""
    loc = D.get((m, 'native', 'local'))
    off = [k for k in D if k[0] == m and k[1] == bw and k[2] != 'local']
    if not loc or not off:
        return None
    k = min(off, key=lambda k: D[k][0])
    return loc[0], D[k][0], k[2]


def table(srv, view):
    print('%s series, %s view: wall J per inference/request: local | best offloaded split | winner' % (srv, view))
    print('%-4s %-8s %-6s | %-24s | %-24s | %-24s | %-24s' % ('blk', 'model', 'band', *[NAMES[c] for c in CLIENTS]))
    for b in BLOCKS:
        Ds = {cl: load(srv, cl, b, view) for cl in CLIENTS}
        for m in sorted({k[0] for k in Ds['ai']}):
            for bw in BANDS:
                cells = []
                for cl in CLIENTS:
                    x = best(Ds[cl], m, bw)
                    cells.append('%-24s' % '-' if not x else '%8.2f %8.2f %-6s' % (x[0], x[1], 'OFF' if x[1] < x[0] else 'loc'))
                print('%-4s %-8s %-6s | %s | %s | %s | %s' % (b, m, bw, *cells))


def compare(view):
    print('Winner per pair, %s view: rtx4090 -> a6000 (only cells that differ; ratio = best offload / local)' % view)
    flips = tot = 0
    for b in BLOCKS:
        R = {cl: load('rtx4090', cl, b, view) for cl in CLIENTS}
        A = {cl: load('a6000', cl, b, view) for cl in CLIENTS}
        for m in sorted({k[0] for k in A['ai']}):
            for bw in BANDS:
                for cl in CLIENTS:
                    x, y = best(R[cl], m, bw), best(A[cl], m, bw)
                    if not x or not y:
                        continue
                    tot += 1
                    wx, wy = x[1] < x[0], y[1] < y[0]
                    if wx != wy:
                        flips += 1
                        print('%-4s %-8s %-6s %-17s rtx4090 %s (%.2f, %s)  a6000 %s (%.2f, %s)' % (
                            b, m, bw, NAMES[cl], 'OFF' if wx else 'loc', x[1] / x[0], x[2],
                            'OFF' if wy else 'loc', y[1] / y[0], y[2]))
    print('%d of %d cells change winner' % (flips, tot))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == 'compare':
        compare(a[1] if len(a) > 1 else 'sys')
    else:
        table(a[0] if a else 'a6000', a[1] if len(a) > 1 else 'sys')
