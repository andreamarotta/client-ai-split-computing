"""Summary of policy_ext.json (see policy_ext.py). Usage: ../../.venv-export/bin/python policy_ext_summary.py -> policy_ext.txt"""
import json, collections, statistics as st, sys, os
B = os.path.dirname(os.path.abspath(__file__)) + '/'
d = json.load(open(B + 'policy_ext.json')); ref = json.load(open(B + 'policy_sim.json'))
rows = collections.defaultdict(dict)
for k, v in d.items():
    cfg, scen, rate = k.split('|'); rows[cfg][(scen, float(rate))] = v
F = ['local', 'offload', 'client', 'static']; out = []
def P(*a): out.append(' '.join(str(x) for x in a))
def stats(x): return 'max %.3f, median %.3f, within 1%%: %d/%d, within 10%%: %d/%d' % (max(x), st.median(x), sum(v <= 1.01 for v in x), len(x), sum(v <= 1.10 for v in x), len(x))
base = rows['base']
chk = max(abs(rows['ref20'][(s, r['rate_total'])][p]['J_req'] / r[p]['J_req'] - 1) for s, rr in ref.items() for r in rr for p in F + ['aware', 'oracle'])
P('ref20 (20 clients) reproduces policy_sim.json: max relative difference %.2e' % chk)
TOP = lambda R: [k for k in R if k[1] == (250.0 if '/poisson/' in k[0] else 60.0)]     # highest rate of each scenario family
sav = lambda R, K, p='aware': (100 * min(1 - R[k][p]['J_req'] / R[k]['local']['J_req'] for k in K), 100 * max(1 - R[k][p]['J_req'] / R[k]['local']['J_req'] for k in K))
for cfg, lab in (('base', 'ResNet-50'), ('mix', 'seven classification models, one per client at random')):
    R = rows[cfg]; P('\n== %s (%d scenarios)' % (lab, len(R)))
    for name, f in (('all', lambda s: True), ('poisson', lambda s: '/poisson/' in s), ('bursty', lambda s: '/bursty/' in s)):
        K = [k for k in R if f(k[0])]
        P('  [%s] load-aware / offline optimum:      ' % name + stats([R[k]['aware']['J_req'] / R[k]['oracle']['J_req'] for k in K]))
        P('  [%s] load-aware / best fixed policy:    ' % name + stats([R[k]['aware']['J_req'] / min(R[k][p]['J_req'] for p in F) for k in K]))
        P('  [%s] best fixed / offline optimum:      ' % name + stats([min(R[k][p]['J_req'] for p in F) / R[k]['oracle']['J_req'] for k in K]))
        P('  [%s] PREDICTED profiles: rule / optimum: ' % name + stats([R[k]['aware_pred']['J_req'] / R[k]['oracle']['J_req'] for k in K]))
        P('  [%s] predicted-profile rule / measured-profile rule: ' % name + stats([R[k]['aware_pred']['J_req'] / R[k]['aware']['J_req'] for k in K]))
    hi = [k for k in R if k[1] == 250.0]
    P('  saving of the rule vs always-local: Poisson 250 req/s %.0f-%.0f %%; bursty 60 req/s %.0f-%.0f %%; top rate of every family %.0f-%.0f %% (predicted profiles %.0f-%.0f %%)' % (*sav(R, hi), *sav(R, [k for k in R if k[1] == 60.0 and '/bursty/' in k[0]]), *sav(R, TOP(R)), *sav(R, TOP(R), 'aware_pred')))
    for k in sorted(TOP(R)): P('     %s %g req/s: local %.3f, rule %.3f, optimum %.3f, best fixed %.3f, saving %.0f %%, offloaded %.0f %%' % (k[0], k[1], R[k]['local']['J_req'], R[k]['aware']['J_req'], R[k]['oracle']['J_req'], min(R[k][p]['J_req'] for p in F), 100 * (1 - R[k]['aware']['J_req'] / R[k]['local']['J_req']), 100 * R[k]['aware']['off_frac']))
    P('  crossover: lowest rate at which the optimum offloads more than 1 %%: ' + '; '.join('%s %g' % (s, min([k[1] for k in R if k[0] == s and R[k]['oracle']['off_frac'] > 0.01] or [float('nan')])) for s in sorted({k[0] for k in R})))
    P('  worst rule/optimum cases: ' + '; '.join('%s %g: %.3f' % (k[0], k[1], R[k]['aware']['J_req'] / R[k]['oracle']['J_req']) for k in sorted(R, key=lambda k: -R[k]['aware']['J_req'] / R[k]['oracle']['J_req'])[:8]))
    P('  worst rule/best-fixed cases: ' + '; '.join('%s %g: %.3f' % (k[0], k[1], R[k]['aware']['J_req'] / min(R[k][p]['J_req'] for p in F)) for k in sorted(R, key=lambda k: -R[k]['aware']['J_req'] / min(R[k][p]['J_req'] for p in F))[:8]))
    P('  offloaded share at 0.02 req/s: client-only %.0f-%.0f %%, load-oblivious %.0f-%.0f %%' % (100 * min(R[k]['client']['off_frac'] for k in R if k[1] == 0.02), 100 * max(R[k]['client']['off_frac'] for k in R if k[1] == 0.02), 100 * min(R[k]['static']['off_frac'] for k in R if k[1] == 0.02), 100 * max(R[k]['static']['off_frac'] for k in R if k[1] == 0.02)))
    P('  feasibility (max over scenarios): peak per-client rate %.3f req/s; busiest client utilization: always-local %.2f, rule %.2f, client-only %.2f; peak ingress %.0f Mb/s; peak offloaded rate %.0f req/s' % tuple(max(R[k]['feas'][f] for k in R) for f in ('rate_client_peak', 'util_local', 'util_rule', 'util_client', 'ingress_Mbps', 'off_rps')))
    P('  at 250 req/s: load-aware saves %.0f-%.0f %% vs always-local (measured profiles), %.0f-%.0f %% (predicted profiles); always-local / optimum up to %.2f' % (
        100 * min(1 - R[k]['aware']['J_req'] / R[k]['local']['J_req'] for k in hi), 100 * max(1 - R[k]['aware']['J_req'] / R[k]['local']['J_req'] for k in hi),
        100 * min(1 - R[k]['aware_pred']['J_req'] / R[k]['local']['J_req'] for k in hi), 100 * max(1 - R[k]['aware_pred']['J_req'] / R[k]['local']['J_req'] for k in hi),
        max(R[k]['local']['J_req'] / R[k]['oracle']['J_req'] for k in R)))
    lo = [k for k in R if k[1] == 0.02]
    P('  at 0.02 req/s: client-only %.0f-%.0f J, load-oblivious %.0f-%.0f J, local %.2f-%.2f J per request' % (
        min(R[k]['client']['J_req'] for k in lo), max(R[k]['client']['J_req'] for k in lo), min(R[k]['static']['J_req'] for k in lo), max(R[k]['static']['J_req'] for k in lo),
        min(R[k]['local']['J_req'] for k in lo), max(R[k]['local']['J_req'] for k in lo)))
    worst = sorted(R, key=lambda k: -R[k]['aware_pred']['J_req'] / R[k]['aware']['J_req'])[:4]
    for k in worst: P('    worst predicted-profile case %s %g req/s: rule(pred) %.3f, rule(meas) %.3f, local %.3f, optimum %.3f, offloaded %.0f %% vs %.0f %%' % (k[0], k[1], R[k]['aware_pred']['J_req'], R[k]['aware']['J_req'], R[k]['local']['J_req'], R[k]['oracle']['J_req'], 100 * R[k]['aware_pred']['off_frac'], 100 * R[k]['aware']['off_frac']))
    an = [(R[k]['analytic']['J_req'] / R[k]['oracle']['J_req']) for k in R if '/poisson/' in k[0]]
    P('  stationary analysis (offload all candidates iff lam_c*s > dP*(1-exp(-lam_c*tail))) / offline optimum, Poisson scenarios: min %.3f, max %.3f' % (min(an), max(an)))
    an2 = [(R[k]['analytic']['gain_W'] > 0) == (R[k]['oracle']['off_frac'] > 0.01) for k in R if '/poisson/' in k[0]]
    P('  stationary condition agrees with the optimum on whether to offload in %d of %d Poisson scenarios' % (sum(an2), len(an2)))
    P('  mean cycle time [ms] at the top rate: ' + '; '.join('%s local %.0f, rule %.0f, optimum %.0f' % (k[0], R[k]['local']['lat_ms'], R[k]['aware']['lat_ms'], R[k]['oracle']['lat_ms']) for k in sorted(TOP(R))))
P('\n== savings window of the rule (ResNet-50; optimum and fixed policies do not depend on it)')
for w in (1, 5, 10, 15, 30, 60):
    R = base if w == 30 else rows['win%g' % w]
    for name, f in (('poisson', lambda s: '/poisson/' in s), ('bursty', lambda s: '/bursty/' in s)):
        K = [k for k in R if f(k[0])]
        P('  window %2d s [%s] rule / optimum: ' % (w, name) + stats([R[k]['aware']['J_req'] / base[k]['oracle']['J_req'] for k in K]) +
          ' | rule / always-local: max %.3f' % max(R[k]['aware']['J_req'] / base[k]['local']['J_req'] for k in K))
P('\n== hold time and hold power of the edge (ResNet-50)')
for cfg, lab in (('tail2', 'hold 2 s'), ('tail4', 'hold 4 s'), ('tail8', 'hold 8 s'), ('base', 'hold 16 s (measured)'), ('tail32', 'hold 32 s'), ('dP0.5', 'hold power x0.5'), ('dP2', 'hold power x2')):
    R = rows[cfg]; K = list(R)
    first = {}
    for (s, r) in sorted(K, key=lambda k: k[1]):
        if R[(s, r)]['oracle']['off_frac'] > 0.01 and s not in first: first[s] = r
    P('  %-22s rule / optimum: ' % lab + stats([R[k]['aware']['J_req'] / R[k]['oracle']['J_req'] for k in K]) +
      ' | optimum starts offloading at %s req/s (min-max over scenarios %g-%g)' % (collections.Counter(first.values()).most_common(3), min(first.values()), max(first.values())) +
      ' | at 250 req/s rule saves %.0f-%.0f %% vs local; top rates %.0f-%.0f %%' % (*sav(R, [k for k in K if k[1] == 250.0]), *sav(R, TOP(R))) +
      ' | client-only at 0.02 req/s: %.0f-%.0f J' % (min(R[k]['client']['J_req'] for k in K if k[1] == 0.02), max(R[k]['client']['J_req'] for k in K if k[1] == 0.02)))
open(B + 'policy_ext.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
