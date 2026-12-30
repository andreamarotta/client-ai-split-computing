"""Dispersion across the repetitions of every measured cell (campaign G, both servers, all blocks): incremental energy
per inference or request, cycle time and client wall energy (the latter sets RHO in policy_ext.py). For each (server, client, model, placement, band) with at least three windows:
relative range (max - min) / median and largest relative deviation from the median.
Usage: ../../.venv-export/bin/python rep_dispersion.py -> rep_dispersion.txt"""
import collections, statistics as st, numpy as np
import series_summary as S
import cost_model_loco as M

agg = collections.defaultdict(list)
for srv in M.SERVERS:
    for cl in S.CLIENTS:
        for b in S.BLOCKS:
            try: rr, idle = S.runs(S.path(srv, cl, b))
            except FileNotFoundError: continue
            ex = S.EXTRA.get(srv, {}).get(cl, {}).get(b)
            rr = [(r, idle) for r in rr]
            if ex:
                rx, ix = S.runs(ex[0]); keys = {(r['model'], r['bw'], r['placement']) for r in rx}
                if ex[1] == 'replace': rr = [x for x in rr if (x[0]['model'], x[0]['bw'], x[0]['placement']) not in keys]
                rr += [(r, ix) for r in rx]
            for r, idl in rr:
                if not S.keep(r) or not r.get('n'): continue
                agg[(srv, cl, r['model'], r['placement'], r['bw'])].append((S.energy(r, idl, 'incr'), r['dt'] / r['n'], S.client_J(r) / r['n']))
rows = []
for k, v in agg.items():
    if len(v) < 3: continue
    for j, name in ((0, 'E'), (1, 't'), (2, 'C')):
        x = [a[j] for a in v]; med = st.median(x)
        if med <= 0: continue
        rows.append((name, k, (max(x) - min(x)) / med, max(abs(a - med) for a in x) / med, len(x)))
out = []
for name, lab in (('E', 'incremental energy'), ('t', 'cycle time'), ('C', 'client wall energy')):
    R = [r for r in rows if r[0] == name]; rng = np.array([r[2] for r in R]); dev = np.array([r[3] for r in R])
    out.append('%s: %d cells with >= 3 windows; relative range (max-min)/median: median %.1f %%, p75 %.1f %%, p90 %.1f %%, '
               'p95 %.1f %%; largest deviation from the median: median %.1f %%, p90 %.1f %%; cells with range > 20 %%: %.1f %%' % (
               lab, len(R), 100 * np.median(rng), 100 * np.percentile(rng, 75), 100 * np.percentile(rng, 90), 100 * np.percentile(rng, 95),
               100 * np.median(dev), 100 * np.percentile(dev, 90), 100 * np.mean(rng > 0.2)))
    for grp, f in (('local', lambda k: k[3] == 'local'), ('offloaded', lambda k: k[3] != 'local')):
        g = np.array([r[2] for r in R if f(r[1])]); out.append('   %-9s n %d: median range %.1f %%, p90 %.1f %%' % (grp, len(g), 100 * np.median(g), 100 * np.percentile(g, 90)))
open(S.B + 'rep_dispersion.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
print('windows per cell:', collections.Counter(len(v) for v in agg.values()).most_common(5))
