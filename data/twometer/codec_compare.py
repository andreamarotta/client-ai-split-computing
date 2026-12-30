"""Campaign C: Celeron vs Jetson (both against a6000). Per model, cut and band: best codec, its incremental J/inf and
ratio to fp32, the local reference, and FLIP when compression turns a losing offload into a winning one. Then the
client-side cost of int8z at native (client wall J/inf, int8z / fp32). Usage: python3 codec_compare.py"""
import json, statistics as st, collections, os
B = os.path.dirname(os.path.abspath(__file__)) + '/'
def load(f):
    d = json.load(open(B + f)); idle = d['idle']['server_wall_W']; agg = collections.defaultdict(list)
    for r in d['runs']:
        n = r['n'] or 1; w, ws = r['client_wall_W'], r.get('client_wall_W_sampled')
        c = ws * r['dt'] if ws is not None and (w < 1 or abs(w - ws) > 0.15 * ws + 0.3) else r['client_wall_J']
        e = c / n if r['placement'] == 'local' else (c + r['server_wall_J'] - idle * r['dt']) / n
        agg[(r['model'], r['placement'], r['bw'], r.get('codec', 'fp32'))].append((e, c / n))
    return {k: (st.median(x[0] for x in v), st.median(x[1] for x in v)) for k, v in agg.items()}
C, J = load('celeron/tm_cel_a6000_c1.json'), load('jetson/tm_jet_a6000_c1.json')
CODECS = ['fp32', 'fp16', 'int8', 'int8z']
print('incremental J/inf: best codec (ratio to fp32), local; FLIP = compression makes offload beat local')
print('%-6s %-13s %-6s | %-34s | %-34s' % ('model', 'cut', 'band', 'Celeron N5105', 'Jetson Orin Nano'))
for m in ['r50', 'vgg', 'deits']:
    for pl in sorted({k[1] for k in C if k[0] == m and k[1] != 'local'}):
        for bw in ['native', '20M', '5M', '1M']:
            out = []
            for D in (C, J):
                f = D[(m, pl, bw, 'fp32')][0]; loc = D[(m, 'local', 'native', 'fp32')][0]
                bc = min(CODECS, key=lambda c: D[(m, pl, bw, c)][0]); b = D[(m, pl, bw, bc)][0]
                out.append('%-5s %7.2f (%.2f) loc %5.2f %s' % (bc, b, b / f, loc, 'FLIP' if f > loc > b else ''))
            print('%-6s %-13s %-6s | %-34s | %-34s' % (m, pl, bw, *out))
print('\nclient wall J/inf at native, int8z / fp32 (encoding cost on the client):')
for m, pl in sorted({(k[0], k[1]) for k in C if k[1] != 'local'}):
    print('  %-6s %-13s Celeron %.2f  Jetson %.2f' % (m, pl, C[(m, pl, 'native', 'int8z')][1] / C[(m, pl, 'native', 'fp32')][1],
                                                     J[(m, pl, 'native', 'int8z')][1] / J[(m, pl, 'native', 'fp32')][1]))
