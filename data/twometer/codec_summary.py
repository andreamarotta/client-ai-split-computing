"""Campaign C (tensor compression at the cuts): per model, cut, band and codec, median over reps of the incremental
energy per inference (client wall + server wall above the block's idle, as series_summary.py incr), latency and bytes
up, with the ratio to fp32 of the same window set. Local (client wall only) as reference.
Usage: python3 codec_summary.py celeron/tm_cel_a6000_c1.json [...]"""
import json, sys, statistics as st, collections
for f in sys.argv[1:]:
    d = json.load(open(f)); idle = d['idle']['server_wall_W']; agg = collections.defaultdict(list)
    for r in d['runs']:
        n = r['n'] or 1
        w, ws = r['client_wall_W'], r.get('client_wall_W_sampled')
        c = ws * r['dt'] if ws is not None and (w < 1 or abs(w - ws) > 0.15 * ws + 0.3) else r['client_wall_J']
        e = c / n if r['placement'] == 'local' else (c + r['server_wall_J'] - idle * r['dt']) / n
        agg[(r['model'], r['placement'], r['bw'], r.get('codec', 'fp32'))].append((e, r['ms'], r['bytes_up_per_inf'], r.get('top1')))
    M = {k: tuple(st.median(x[i] for x in v) for i in range(3)) for k, v in agg.items()}
    print('%s (idle server %.1f W): incremental J/inf, ms/inf, kB up; ratio to fp32' % (f, idle))
    for m in ['r50', 'vgg', 'deits']:
        loc = M.get((m, 'local', 'native', 'fp32'))
        print('%s local: %.2f J, %.0f ms' % (m, loc[0], loc[1]))
        for pl in sorted({k[1] for k in M if k[0] == m and k[1] != 'local'}):
            for bw in ['native', '20M', '5M', '1M']:
                row = []
                for c in ['fp32', 'fp16', 'int8', 'int8z']:
                    x = M.get((m, pl, bw, c)); b = M.get((m, pl, bw, 'fp32'))
                    row.append('%7.2f J %6.0f ms %5.0f kB (%.2f)' % (x[0], x[1], x[2] / 1e3, x[0] / b[0]) if x else '-')
                print('  %-13s %-6s | %s' % (pl, bw, ' | '.join(row)))
