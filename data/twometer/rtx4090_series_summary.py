"""Campaign G, server rtx4090: per workload and band, system wall energy (client wall + server wall) per inference (CV,
Whisper) or per request (LLM/VLM), median over repetitions, for local execution and for the best offloaded split, on the
four clients. Corrections: Jetson block 1 uses the 0.5 A re-measured windows (tm_jet_rtx4090_b1_cr05.json); the AI PC block 5
adds the 19 re-measured windows (tm_ai_rtx4090_b5_rr.json); windows with a broken client integrator (|integrator - sampled| >
15 %, CV only) use the 5 Hz sampled client power. Usage: python3 rtx4090_series_summary.py"""
import json, statistics as st, collections, os
B = os.path.dirname(os.path.abspath(__file__)) + '/'
CL = [('cel', 'celeron/tm_cel_rtx4090_%s_%s.json'), ('pi', 'rpi4/tm_pi_rtx4090_%s.json'), ('jet', 'jetson/tm_jet_rtx4090_%s.json'), ('ai', 'aipc/tm_ai_rtx4090_%s.json')]
EXTRA = {'jet': {'b1': ('jetson/tm_jet_rtx4090_b1_cr05.json', 'replace')}, 'ai': {'b5': ('aipc/tm_ai_rtx4090_b5_rr.json', 'add')}}
def E(r):
    w, ws = r.get('client_wall_W'), r.get('client_wall_W_sampled')
    if ws is not None and r['model'] not in ('wt', 'wb') and (w < 1 or abs(w - ws) > 0.15 * ws + 0.3):
        return (ws * r['dt'] + r['server_wall_J']) / (r['n'] or 1)
    return r['system_wall_J_per_req' if 'tokens_out' in r else 'system_wall_J_per_inf']
def keep(r):
    if 'tokens_out' not in r and r.get('fps', 'max') != 'max': return False
    return r.get('netem_ms', 0) in (0, None) and r.get('bg', 0) in (0, None)
def load(cl, pat, b):
    f = B + (pat % ('r2' if b in ('b1', 'b4') else 'r3', b) if cl == 'cel' else pat % b)
    agg = collections.defaultdict(list)
    for r in json.load(open(f))['runs']:
        if keep(r): agg[(r['model'], r['bw'], r['placement'])].append((E(r), r.get('e2e_ms', r.get('ms'))))
    ex = EXTRA.get(cl, {}).get(b)
    if ex:
        new = collections.defaultdict(list)
        for r in json.load(open(B + ex[0]))['runs']:
            if keep(r): new[(r['model'], r['bw'], r['placement'])].append((E(r), r.get('ms')))
        for k, v in new.items(): agg[k] = v if ex[1] == 'replace' else agg[k] + v
    return {k: (st.median(e for e, _ in v), st.median(t for _, t in v)) for k, v in agg.items()}
def cell(D, m, bw):
    loc = D.get((m, 'native', 'local')); off = [k for k in D if k[0] == m and k[1] == bw and k[2] != 'local']
    if not loc or not off: return '%-24s' % '-'
    k = min(off, key=lambda k: D[k][0])
    return '%8.2f %8.2f %-6s' % (loc[0], D[k][0], ('OFF' if D[k][0] < loc[0] else 'loc'))
if __name__ == '__main__':
    print('system wall J per inference/request: local | best offloaded split | winner')
    print('%-4s %-8s %-6s | %-24s | %-24s | %-24s | %-24s' % ('blk', 'model', 'band', 'Celeron N5105', 'Pi 4', 'Jetson Orin Nano', 'AI PC 288V (NPU)'))
    for b in ['b1', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9']:
        Ds = {cl: load(cl, p, b) for cl, p in CL}
        for m in sorted({k[0] for k in Ds['ai']}):
            for bw in ['native', '20M', '5M', '1M']:
                print('%-4s %-8s %-6s | %s | %s | %s | %s' % (b, m, bw, *[cell(Ds[cl], m, bw) for cl, _ in CL]))
