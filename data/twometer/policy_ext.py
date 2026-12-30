"""Extensions of the trace-driven policy evaluation (policy_sim.py), all on existing measurements:
  base   same scenarios as policy_sim.py, plus the policies driven by PREDICTED client profiles: each client class is
         held out of the cost-model fit and calibrated with five windows (cost_model_loco.py, level 2); the orchestrator
         decides with the predicted costs, the energy is accounted with the measured ones.
  mix    each client runs one of the seven classification models, drawn at random (mixed workloads).
  win    load-aware rule with savings windows of 1-60 s.
  tail   hold times of 2-32 s and hold powers of 0.5x-2x the measured ones (every policy and the offline optimum).
  edge   marginal energy of the edge (e_s) doubled: the open-loop sweep of the load campaign gives 1.6-2 times the
         fitted value on the RTX 4090 (edge_model_check.py). Run apart: policy_ext.py edge -> policy_ext_edge.json.
  state  state-aware variants of the rule, which also look at the hold of the edge (run apart: policy_ext.py state):
         aware_st  = the rule, plus: while the edge is warm, offload a candidate if extending the hold costs less than
                     its saving (dP * extension < s_i);
         marginal  = only that test (never warms a cold edge: the 'greedy' policy of policy_sim.py);
         aware_hy  = the rule with hysteresis: once enabled, offloading stays enabled until R < 0.5 dP.
  lat    only the cuts that are not slower than local execution are candidates (run apart: policy_ext.py lat).
  ref20  the 20-client population of policy_sim.py, kept only to check this code against policy_sim.json.
Resolution of the profiles: a saving s_i is kept only if it exceeds RHO times the sum of the two client wall energies it
is computed from (local execution and the best cut); RHO = 8 % is the 95th percentile of the range of the client energy
across the repetitions of a cell (rep_dispersion.py). Without it the accelerator clients would 'offload' ResNet-50 at
deep cuts for 4-14 mJ, i.e. 2-5 % of those energies. Applied to the rule, the offline optimum and the stationary analysis
(not to the fixed baselines, nor to ref20).
Population: 1000 clients, 250 per class, so that every scenario is feasible: at the highest aggregate rate each client
issues at most 0.24 req/s, which it sustains both locally and on a 5 Mb/s uplink. With 20 clients the same aggregate
rates meant up to 10 req/s per client (40 in a burst), which a Pi 4 (2.7 req/s) or a Celeron (7.1 req/s) cannot serve.
Rates: three decades of sparse traffic (0.02-2 req/s), then a dense grid around the load at which offloading starts to
pay, up to 250 req/s with Poisson arrivals (125 full offloads per second, below the ~150 that the gigabit ingress
carries). Bursts multiply the rate by four, so bursty scenarios stop at an average of 60 req/s (peak 240). This gives
96 scenarios per setting. The first evaluation used 0.02-200 on a decade grid (68 scenarios; outputs kept as *_grid68.*):
it had one or two points where the rule differs from always-local and none on the threshold. Each simulation also reports
feasibility figures ('feas'): peak utilization of the busiest client under always-local, the rule and client-only
(peak per-client rate x cycle time), peak ingress traffic and peak offloaded rate with every candidate offloading.
Also: stationary (Poisson) analysis of the rule, lam_c * s_mean > dP * (1 - exp(-lam_c * tail)), against the simulation.
Event generation and energy accounting are those of policy_sim.py (checked: 'base' reproduces policy_sim.json).
Usage: ../../.venv-export/bin/python policy_ext.py   -> policy_ext.json, policy_ext.txt"""
import json, math, collections, os, sys, statistics as st, multiprocessing as mp
import numpy as np
import cost_model_loco as M
import series_summary as S
import policy_sim as PS

B = PS.B; D = PS.D; P = PS.P; IDLE_CL = PS.IDLE_CL
MODELS7 = ['r50', 'vgg', 'r152', 'mnv3', 'effb0', 'deits', 'dqn']
AGG_P = [0.02, 0.2, 2.0, 20.0, 40.0, 60.0, 80.0, 100.0, 125.0, 150.0, 200.0, 250.0]   # aggregate rates, Poisson [req/s]
AGG_B = [0.02, 0.2, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0]        # aggregate rates, bursty [req/s]
AGG_OLD = [0.02, 0.06, 0.2, 0.6, 2.0, 6.0, 20.0, 60.0, 200.0]                        # grid of policy_sim.py (ref20)
N_PER = 250                                                    # clients per class
RHO = 0.08                                                     # resolution of the profiles (see above)
_LOCO = {}


def loco(h):
    if h not in _LOCO:
        Pl = M.fit(D, [c for c in S.CLIENTS if c != h]); _LOCO[h] = (Pl, M.calibrate(D, h, Pl, 2))
    return _LOCO[h]


def pred_options(h, s, m, bw):
    """Same cells and order as PS.options, with time and energies predicted for the held-out client h."""
    Pl, C = loco(h); out = []
    for (s2, h2, m2, pl, b2), (t, E, by, W) in D.items():
        if (s2, h2, m2) != (s, h, m): continue
        if pl == 'local' and b2 == 'native' or pl != 'local' and b2 == bw:
            tp, Ep = M.predict((s, h, m, pl, b2), by, C, Pl); gh, gt = M.gfl(m, pl)
            if pl == 'local': cj = C['P_act'] * tp
            else:
                R = C['R'] * Pl['eta'][m] * C['phi'].get(M.FAMILY[m], 1.0); th = (C['t0'] + gh / R) if gh else 0.0
                cj = C['P_act'] * th + C['P_com'] * (tp - th)
            out.append((pl, tp, max(cj - IDLE_CL[h] * tp, 0.0), Ep, gt))
    return out


def events(n_per, rate, bands, seed, horizon, bursty):
    rng = np.random.default_rng(seed)
    clients = [(h, bands[rng.integers(len(bands))]) for h in S.CLIENTS for _ in range(n_per)]
    ev = []
    for i, _ in enumerate(clients):
        t = rng.exponential(1 / rate)
        while t < horizon:
            if (not bursty) or (int(t // 60) % 4 == 0): ev.append((t, i))
            t += rng.exponential(1 / (rate * (4 if bursty else 1)))
    ev.sort()
    return clients, ev


def decide(o, dP, e, tail, dP0, adjust, lat_cap=None, e0=None, res=None):
    """Per-client choices from a profile o: indices of local, cut0, client-only, load-oblivious, best warm cut; saving."""
    il = next(j for j, x in enumerate(o) if x[0] == 'local'); i0 = next(j for j, x in enumerate(o) if x[0] == 'cut0')
    ic = min(range(len(o)), key=lambda j: o[j][2])
    def einc(x):                                         # back-to-back incremental energy under the hold (dP, tail)
        if x[0] == 'local' or not adjust: return x[3]
        return x[3] - dP0 * min(x[1], M.TAIL) + dP * min(x[1], tail) + (e - (e if e0 is None else e0)) * x[4]
    ist = min(range(len(o)), key=lambda j: einc(o[j]))
    off = [j for j, x in enumerate(o) if x[0] != 'local']
    if lat_cap is not None:                              # latency constraint: only cuts no slower than lat_cap x local
        off = [j for j in off if o[j][1] <= lat_cap * o[il][1]]
    if not off: return {'local': il, 'offload': i0, 'client': ic, 'static': ist, 'best': il, 'sav': 0.0}
    ib = min(off, key=lambda j: o[j][2] + e * o[j][4])
    sv = max(o[il][2] - (o[ib][2] + e * o[ib][4]), 0.0)
    if res is not None:                                  # res = (RHO, idle power of the client): saving below the resolution
        if sv <= res[0] * (o[il][2] + o[ib][2] + res[1] * (o[il][1] + o[ib][1])): sv = 0.0
    return {'local': il, 'offload': i0, 'client': ic, 'static': ist, 'best': ib, 'sav': sv}


def account(ev, true, idx_of, dP, e, tail):
    """Energy per request (clients above idle + edge above idle), offloaded share, mean cycle time."""
    high_end = -1e9; Ecl = Ee = 0.0; lat = 0.0; n_off = 0
    for k, (t0, i) in enumerate(ev):
        c = true[i][idx_of(k, i)]; Ecl += c[2]; lat += c[1]
        if c[0] != 'local':
            ts = t0 + c[1]; n_off += 1
            Ee += dP * max(0.0, ts + tail - max(high_end, ts)) + e * c[4]
            high_end = max(high_end, ts + tail)
    n = max(len(ev), 1)
    return {'J_req': (Ecl + Ee) / n, 'off_frac': n_off / n, 'lat_ms': 1e3 * lat / n}


def account_state(ev, true, dt, dP, e, tail, win, mode):
    """Sequential simulation of the state-aware variants (see the docstring): the decision uses the hold of the edge."""
    high_end = -1e9; Ecl = Ee = 0.0; lat = 0.0; n_off = 0; hist = collections.deque(); Rsum = 0.0; on = False
    for t0, i in ev:
        d = dt[i]; sv = d['sav']; hist.append((t0, sv)); Rsum += sv
        while hist and hist[0][0] < t0 - win: Rsum -= hist.popleft()[1]
        R = Rsum / win; b = true[i][d['best']]; ts = t0 + b[1]
        ext = max(0.0, ts + tail - max(high_end, ts)); warm = high_end > ts
        if mode == 'aware_st': off = sv > 0 and (R > dP or (warm and dP * ext < sv))
        elif mode == 'marginal': off = sv > 0 and dP * ext < sv
        else:                                                # hysteresis
            on = (R > dP) if not on else (R > 0.5 * dP); off = sv > 0 and on
        c = b if off else true[i][d['local']]; Ecl += c[2]; lat += c[1]
        if off:
            n_off += 1; Ee += dP * ext + e * c[4]; high_end = max(high_end, ts + tail)
    n = max(len(ev), 1)
    return {'J_req': (Ecl + Ee) / n, 'off_frac': n_off / n, 'lat_ms': 1e3 * lat / n}


def aware_flags(ev, sav, dP, win):
    hist = collections.deque(); Rsum = 0.0; out = [False] * len(ev)
    for k, (t0, i) in enumerate(ev):
        hist.append((t0, sav[i])); Rsum += sav[i]
        while hist and hist[0][0] < t0 - win: Rsum -= hist.popleft()[1]
        out[k] = sav[i] > 0 and Rsum / win > dP
    return out


def sim(task):
    s = task['s']; bursty = task['bursty']; bands = task['bands']; rate = task['rate']; seed = task['seed']
    models = task.get('models', ['r50']); win = task.get('win', 30.0); tail = task.get('tail', M.TAIL)
    dP0 = P[s]['dP']; dP = dP0 * task.get('dP_scale', 1.0); e0 = P[s]['e']; e = e0 * task.get('e_scale', 1.0); pols = task['pols']
    clients, ev = events(task['n_per'], rate, bands, seed, 3600.0, bursty)
    mrng = np.random.default_rng(1000 + seed)
    cm = [models[mrng.integers(len(models))] if len(models) > 1 else models[0] for _ in clients]
    true = [PS.options(h, s, m, bw) for (h, bw), m in zip(clients, cm)]
    adjust = (tail != M.TAIL) or (dP != dP0) or (e != e0)
    rho = task.get('rho', RHO); rsl = [(rho, IDLE_CL[h]) if rho else None for h, _ in clients]
    dt = [decide(o, dP, e, tail, dP0, adjust, task.get('lat_cap'), e0, r) for o, r in zip(true, rsl)]
    res = {}
    for pol in ('local', 'offload', 'client', 'static'):
        if pol in pols: res[pol] = account(ev, true, lambda k, i, p=pol: dt[i][p], dP, e, tail)
    if 'aware' in pols:
        fl = aware_flags(ev, [d['sav'] for d in dt], dP, win)
        res['aware'] = account(ev, true, lambda k, i: dt[i]['best'] if fl[k] else dt[i]['local'], dP, e, tail)
    for mode in ('aware_st', 'marginal', 'aware_hy'):
        if mode in pols: res[mode] = account_state(ev, true, dt, dP, e, tail, win, mode)
    if 'oracle' in pols:
        cand = [k for k, (t0, i) in enumerate(ev) if dt[i]['sav'] > 0]
        pick = PS.oracle([ev[k][0] + true[ev[k][1]][dt[ev[k][1]]['best']][1] for k in cand], [dt[ev[k][1]]['sav'] for k in cand], dP, tail)
        opt = {cand[j] for j in pick}
        res['oracle'] = account(ev, true, lambda k, i: dt[i]['best'] if k in opt else dt[i]['local'], dP, e, tail)
    if any(p.endswith('_pred') for p in pols):           # decisions from the five-window profiles, energy from measurements
        pred = [pred_options(h, s, m, bw) for (h, bw), m in zip(clients, cm)]
        dp = [decide(o, dP, e, tail, dP0, False, res=r) for o, r in zip(pred, rsl)]
        res['client_pred'] = account(ev, true, lambda k, i: dp[i]['client'], dP, e, tail)
        res['static_pred'] = account(ev, true, lambda k, i: dp[i]['static'], dP, e, tail)
        fl = aware_flags(ev, [d['sav'] for d in dp], dP, win)
        res['aware_pred'] = account(ev, true, lambda k, i: dp[i]['best'] if fl[k] else dp[i]['local'], dP, e, tail)
    # stationary (Poisson) analysis: offload every candidate iff lam_c * s_mean > dP * (1 - exp(-lam_c * tail))
    lam = rate; cnd = [d['sav'] for d in dt if d['sav'] > 0]; lam_c = lam * len(cnd)
    gain = lam * sum(cnd) - dP * (1 - math.exp(-lam_c * tail)) if cnd else 0.0
    eloc = lam * sum(true[i][dt[i]['local']][2] for i in range(len(clients)))
    res['analytic'] = {'J_req': (eloc - max(gain, 0.0)) / (lam * len(clients)), 'gain_W': gain, 'lam_c': lam_c, 'sav_rate_W': lam * sum(cnd)}
    rp = rate * (4 if bursty else 1); cnd_i = [i for i, d in enumerate(dt) if d['sav'] > 0]
    res['feas'] = {'util_local': max(rp * true[i][dt[i]['local']][1] for i in range(len(clients))),
                   'util_rule': max([rp * true[i][dt[i]['best']][1] for i in cnd_i] or [0.0]),
                   'util_client': max(rp * true[i][dt[i]['client']][1] for i in range(len(clients))),
                   'ingress_Mbps': sum(rp * D[(s, clients[i][0], cm[i], true[i][dt[i]['best']][0], clients[i][1])][2] * 8 for i in cnd_i) / 1e6,
                   'off_rps': rp * len(cnd_i), 'rate_client_peak': rp}
    return task, res, len(ev)


def tasks():
    out = []
    def scen(kind, **kw):
        for s in M.SERVERS:
            for bursty in (False, True):
                for bset, bname in ((['native', '20M', '5M'], 'mixed'), (['native'], 'gigabit')):
                    for a in kw.get('grid', AGG_B if bursty else AGG_P):
                        for seed in range(3):
                            n = kw.get('n_per', N_PER)
                            out.append(dict(kind=kind, s=s, bursty=bursty, bands=bset, bname=bname, rate=a / (4 * n), agg=a, seed=seed, **{'n_per': n, **kw}))
    ALL = ['local', 'offload', 'client', 'static', 'aware', 'oracle']
    scen('base', pols=ALL + ['aware_pred'], cfg='base')
    scen('mix', pols=ALL + ['aware_pred'], models=MODELS7, cfg='mix')
    for w in (1.0, 5.0, 10.0, 15.0, 60.0): scen('win', pols=['aware'], win=w, cfg='win%g' % w)
    for tl in (2.0, 4.0, 8.0, 32.0): scen('tail', pols=['local', 'client', 'static', 'aware', 'oracle'], tail=tl, cfg='tail%g' % tl)
    for sc in (0.5, 2.0): scen('tail', pols=['local', 'client', 'static', 'aware', 'oracle'], dP_scale=sc, cfg='dP%g' % sc)
    scen('lat', pols=['local', 'aware', 'oracle'], lat_cap=1.0, cfg='lat1')           # offload only if not slower than local
    scen('lat', pols=['local', 'aware', 'oracle'], lat_cap=1.0, models=MODELS7, cfg='lat1mix')
    scen('state', pols=['local', 'aware', 'aware_st', 'marginal', 'aware_hy', 'oracle'], cfg='state')
    scen('edge', pols=['local', 'client', 'static', 'aware', 'oracle'], e_scale=2.0, cfg='e2')
    scen('ref20', pols=ALL, n_per=5, grid=AGG_OLD, rho=0.0, cfg='ref20')              # population of policy_sim.py (code check only)
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None          # e.g. 'lat': run one kind, write policy_ext_<kind>.json
    T = [t for t in tasks() if (t['kind'] == only if only else t['kind'] not in ('lat', 'edge', 'state'))]; print('%d simulations' % len(T), flush=True)
    for h in S.CLIENTS: loco(h)
    with mp.get_context('fork').Pool(max(1, (os.cpu_count() or 4) - 1)) as pool:
        R = pool.map(sim, T, chunksize=4)
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for t, res, n in R:
        key = '%s|%s/%s/%s|%g' % (t['cfg'], t['s'], 'bursty' if t['bursty'] else 'poisson', t['bname'], t['agg'])
        for pol, v in res.items(): agg[key][pol].append(v)
    out = {k: {pol: {f: float((np.max if pol == 'feas' else np.mean)([x[f] for x in v])) for f in v[0]} for pol, v in d.items()} for k, d in agg.items()}
    name = 'policy_ext_%s.json' % only if only else 'policy_ext.json'
    json.dump(out, open(B + name, 'w'), indent=1)
    print('written %s (%d rows)' % (name, len(out)))


if __name__ == '__main__':
    main()
