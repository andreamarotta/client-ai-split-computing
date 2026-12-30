"""Check of the edge-energy model used by the trace-driven evaluation (policy_sim.py / policy_ext.py) against the
open-loop Poisson sweep of the load campaign on the RTX 4090 edge (data/campaign_4090/results_4090net/rate_r50_cut*.json),
an independent session: other days, a different load generator, a batching server, eight concurrent connections.
The simulator charges a warm edge  dP_s + e_s * G_tail * lambda  above idle (dP_s, e_s fitted on the placement
campaign by cost_model_loco.py). Here the same expression, plus the idle wall power of the edge in the placement
campaign, is compared with the wall power measured in each 8 s window of the sweep (sampled power of the meter).
The A6000 edge had no wall meter in its load campaign: for it only the fitted parameters are compared with the
sensor-level fit of that campaign (data/campaign_4090/compare_edges.txt).
Usage: ../../.venv-export/bin/python edge_model_check.py -> edge_model_check.txt"""
import json, os, statistics as st
import numpy as np
import cost_model_loco as M
import series_summary as S
B = os.path.dirname(os.path.abspath(__file__)) + '/'
P = M.fit(M.dataset(), S.CLIENTS); out = []
def pr(*a): out.append(' '.join(str(x) for x in a))
idle = st.median(st.median(v) for k, v in M.IDLE_W.items() if k[0] == 'rtx4090')
dP = P['rtx4090']['dP']; e = P['rtx4090']['e']
pr('RTX 4090 edge, model: idle %.1f W (placement campaign) + hold %.1f W + %.1f mJ per tail GFLOP' % (idle, dP, 1e3 * e))
allerr = []; allinc = []
for cut in ('cut0', 'cut6'):
    G = M.gfl('r50', 'cut0' if cut == 'cut0' else 'cut6_gap')[1]
    R = [r for r in json.load(open(B + '../campaign_4090/results_4090net/rate_r50_%s.json' % cut))['runs'] if r.get('rate_target') and r.get('wall_J_sampled')]
    pr('\nResNet-50 %s: %.1f mJ per inference in the model' % (cut, 1e3 * e * G))
    by = {}
    for r in R: by.setdefault(r['rate_target'], []).append(r)
    for tgt in sorted(by):
        lam = np.mean([r['rate_served'] for r in by[tgt]]); meas = np.mean([r['wall_J_sampled'] / r['wall_dt'] for r in by[tgt]])
        raw = np.mean([r['wall_J_total'] / r['wall_dt'] for r in by[tgt]]); pred = idle + dP + e * G * lam
        allerr += [pred / meas - 1, pred / raw - 1]; allinc += [(pred - idle) / (meas - idle) - 1, (pred - idle) / (raw - idle) - 1]
        pr('  %6.0f req/s: measured %.1f W (sampled; integrator %.1f W), model %.1f W, error %+.1f %% (%+.1f %%) | above the idle of the placement campaign: %.1f W vs %.1f W, error %+.0f %% (%+.0f %%)'
           % (lam, meas, raw, pred, 100 * (pred / meas - 1), 100 * (pred / raw - 1), meas - idle, pred - idle, 100 * ((pred - idle) / (meas - idle) - 1), 100 * ((pred - idle) / (raw - idle) - 1)))
    lam = np.array([r['rate_served'] for r in R]); A = np.c_[np.ones_like(lam), lam]
    for k in ('wall_J_sampled', 'wall_J_total'):
        a, b = np.linalg.lstsq(A, np.array([r[k] / r['wall_dt'] for r in R]), rcond=None)[0]
        pr('  linear fit of the measured wall power (%s): %.1f W + %.0f mJ per inference; model %.1f W + %.0f mJ' % (k.split('_')[-1], a, 1e3 * b, idle + dP, 1e3 * e * G))
pr('\nwall power of the warm edge, model vs sweep, over both cuts and both readings of the meter: error from %+.1f %% to %+.1f %%, median |error| %.1f %%'
   % (100 * min(allerr), 100 * max(allerr), 100 * st.median(abs(x) for x in allerr)))
pr('power above the idle of the placement campaign: error from %+.0f %% to %+.0f %%, median |error| %.0f %%' % (100 * min(allinc), 100 * max(allinc), 100 * st.median(abs(x) for x in allinc)))
pr('\nmarginal energy of a full ResNet-50 offload: model %.0f mJ (RTX 4090), %.0f mJ (A6000); load sweeps: 133 mJ sensors, 150-179 mJ wall (RTX 4090), 204 mJ sensors (A6000)'
   % (1e3 * e * M.gfl('r50', 'cut0')[1], 1e3 * P['a6000']['e'] * M.gfl('r50', 'cut0')[1]))
pr('hold power: model %.0f W (RTX 4090), %.0f W (A6000) at the wall; sweeps, sensors above sensor idle: %.0f W (61.9 - 15), %.0f W (87.7 - 24)' % (dP, P['a6000']['dP'], 61.9 - 15, 87.7 - 24))
open(B + 'edge_model_check.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
