"""13/11 rtx4090 campaign: wall energy per window recomputed with the meter's sampled power (wall_J_sampled = mean of the
1 Hz power readings x window) instead of the raw integrator difference (wall_J_total), which loses up to +-1 s per
window edge (8 s windows here, integrator restarted 0.4 s after reset). Prints the raw/sampled ratio over all windows
and refits E(lambda) = P_ready/lambda + e_marg at the wall on the open-loop rate sweeps. Usage: python3 wall_recheck.py"""
import json, glob, statistics as st, os
import numpy as np
B = os.path.dirname(os.path.abspath(__file__)) + '/'
rat = []
for f in sorted(glob.glob(B + 'results_4090*/*.json')):
    for r in json.load(open(f))['runs']:
        if r.get('wall_J_total') and r.get('wall_J_sampled'): rat.append(r['wall_J_total'] / r['wall_J_sampled'])
s = sorted(rat)
print('raw / sampled wall energy over %d windows of 8 s: median %.3f, p5 %.3f, p95 %.3f, range %.3f-%.3f'
      % (len(s), st.median(s), s[len(s) // 20], s[19 * len(s) // 20], s[0], s[-1]))
for f in ['results_4090net/rate_r50_cut0.json', 'results_4090net/rate_r50_cut6.json']:
    R = [r for r in json.load(open(B + f))['runs'] if r.get('rate_target') and r.get('wall_J_sampled')]
    lam = np.array([r['rate_served'] for r in R]); A = np.c_[1 / lam, np.ones_like(lam)]
    out = []
    for k in ('wall_J_total', 'wall_J_sampled'):
        P, e = np.linalg.lstsq(A, np.array([r[k] / r['served'] for r in R]), rcond=None)[0]; out.append('%s P=%.1f W e=%.0f mJ' % (k.split('_')[-1], P, 1e3 * e))
    print('%-32s n=%2d  %s' % (os.path.basename(f), len(R), ' | '.join(out)))
