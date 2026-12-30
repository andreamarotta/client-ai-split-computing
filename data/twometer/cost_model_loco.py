"""Campaign G, cost-model validation without new hardware: leave-one-client-out (LOCO) on the CV classification blocks
(b1: r50, vgg, r152; b4: mnv3, effb0, deits, dqn), back-to-back windows, no background, no netem, both servers.

Model (one inference cycle, incremental accounting as in series_summary.py incr):
  local:    t = t0_h + G_full / R_hm               E = P_act * t
  offload:  t_head = t0_h + G_head / R_hm (0 for cut0)
            t = t_head + 8 * bytes / B + tau_S + a_S * G_tail          (B = B_nat,h at native, kappa * nominal when shaped)
            E = P_act * t_head + P_com,h * (t - t_head) + dP_S * min(t, 16 s) + e_S * G_tail
  R_hm = R_h * eta_m: client throughput on R50 times a model factor (R50 = 1); t0_h = per-call overhead of the client.
Shared parameters, fitted on the three training clients: eta_m (alternating least squares with each training client's
t0_h and R_h on its local windows), kappa, tau_S and a_S (least squares on the communication part of the cycle),
dP_S and e_S (server energy above idle, least squares).
Held-out client h: calibrated from THREE windows only, on a6000: R50 and DQN local (R_h, call overhead t0_h, P_act) and
R50 cut0 at native (P_com,h, B_nat,h). Everything else of h (6 other models, every cut, every band, both servers) is predicted and compared.
Outputs: error of predicted energy and time per held-out client, and placement decisions (argmin predicted energy over
local + all cuts per server, model and band) vs the measured optimum: agreement and energy regret.
Views: incr (main) and sys0 (dedicated server: the server's idle power x cycle time is added to every placement,
measured and predicted alike; it penalises slow local execution).
Usage: ../../.venv-export/bin/python cost_model_loco.py"""
import json, os, statistics as st, collections, math
import numpy as np
import series_summary as S

B = S.B
F = json.load(open(B + 'flops.json'))
NOM = {'20M': 20e6, '5M': 5e6, '1M': 1e6}
TAIL = 16.0     # s the server GPU stays in its high-power state after a request (gpu_tail.py: 15-17 s)
SERVERS = ['rtx4090', 'a6000']


def gfl(m, pl):
    if pl == 'local': return F[m]['full'], 0.0
    if pl == 'cut0': return 0.0, F[m]['full']
    return F[m][pl]['head'], F[m][pl]['tail']


def dataset():
    """Median over reps of every (server, client, model, placement, band) cell: t [s], E incr [J], bytes, client W."""
    agg = collections.defaultdict(list)
    for srv in SERVERS:
        for cl in S.CLIENTS:
            for b in ('b1', 'b4'):
                rr, idle = S.runs(S.path(srv, cl, b))
                ex = S.EXTRA.get(srv, {}).get(cl, {}).get(b)
                if ex:
                    rx, ix = S.runs(ex[0]); keys = {(r['model'], r['bw'], r['placement']) for r in rx}
                    if ex[1] == 'replace': rr = [r for r in rr if (r['model'], r['bw'], r['placement']) not in keys]
                    rr = [(r, idle) for r in rr] + [(r, ix) for r in rx]
                else:
                    rr = [(r, idle) for r in rr]
                for r, idl in rr:
                    if not S.keep(r) or not r['n']: continue
                    m, pl = r['model'], r['placement']
                    if m not in F or (pl not in ('local', 'cut0') and pl not in F[m]): continue
                    n = r['n']; c = S.client_J(r)
                    by = r['bytes_up_per_inf'] + r['bytes_down_per_inf'] if 'bytes_up_per_inf' in r else None
                    if by is not None: BYTES[(m, pl)] = by                  # deterministic per model and cut
                    agg[(srv, cl, m, pl, r['bw'])].append((r['dt'] / n, S.energy(r, idl, 'incr'), by, c / r['dt']))
                    IDLE_W.setdefault((srv, cl), []).append(idl)
    out = {}
    for k, v in agg.items():                                               # older rtx4090 windows lack the byte counters
        v = [(a, b, c if c is not None else BYTES.get((k[2], k[3]), 0.0), d) for a, b, c, d in v]
        out[k] = tuple(st.median(x[i] for x in v) for i in range(4))
    return out
BYTES = {}
IDLE_W = {}     # (server, client) -> idle server wall W of the blocks (sys0 view = incr + idle W x cycle time)
FAMILY = {'r50': 'conv', 'vgg': 'conv', 'r152': 'conv', 'mnv3': 'dw', 'effb0': 'dw', 'deits': 'vit', 'dqn': 'tiny'}
PROBE = {'dw': 'mnv3', 'vit': 'deits'}          # level 2: one local probe window per operator family


def fit(D, train):
    """Shared parameters from the training clients."""
    # local time t = t0_h + G_m / (R_h * eta_m): per-client call overhead t0_h and R50 throughput R_h, shared model
    # factors eta_m (R50 = 1); alternating least squares on the training clients' local windows (both servers)
    loc = {(h, m): st.mean(D[(s, h, m, 'local', 'native')][0] for s in SERVERS if (s, h, m, 'local', 'native') in D)
           for h in train for m in F if any((s, h, m, 'local', 'native') in D for s in SERVERS)}
    eta = {m: 1.0 for m in F}; cli = {}
    for _ in range(50):
        for h in train:
            ms = [m for m in F if (h, m) in loc]; t = np.array([loc[(h, m)] for m in ms])
            A = np.array([[1.0, F[m]['full'] / eta[m]] for m in ms]) / t[:, None]
            t0, invR = np.linalg.lstsq(A, np.ones(len(ms)), rcond=None)[0]
            cli[h] = (max(t0, 0.0), invR)
        for m in F:
            v = [F[m]['full'] * cli[h][1] / max(loc[(h, m)] - cli[h][0], 0.05 * loc[(h, m)]) for h in train if (h, m) in loc]
            eta[m] = math.exp(np.mean(np.log(v)))
        e0 = eta['r50']; eta = {m: v / e0 for m, v in eta.items()}
    P = {'eta': eta, 'cli': cli}
    # per training client: R_hm from its own local windows; time residual of offload windows -> link and server terms
    for s in SERVERS:
        X, y, Xe, ye, wt, wE = [], [], [], [], [], []
        for (s2, h, m, pl, bw), (t, E, by, W) in D.items():
            if s2 != s or h not in train or pl == 'local': continue
            loc = D.get((s, h, m, 'local', 'native'))
            if not loc: continue
            gh, gt = gfl(m, pl); t0, invR = cli[h]; th = (t0 + gh * invR / eta[m]) if gh else 0.0
            row = [0.0] * (2 + len(train) + 1)
            if bw == 'native': row[2 + train.index(h)] = 8 * by          # 1 / B_nat,h
            else: row[0] = 8 * by / NOM[bw]                                # 1 / kappa
            row[1] = 1.0; row[-1] = gt                                     # tau_S, a_S
            X.append(row); y.append(t - th); wt.append(1 / t)
            # server energy above idle: E - client part, with P_act from local and P_com,h from the cut0 native window
            c0 = D.get((s, h, m, 'cut0', 'native')) or D.get((s, h, 'r50', 'cut0', 'native'))
            Ecli = loc[3] * th + c0[3] * (t - th)
            Xe.append([min(t, TAIL), gt]); ye.append(E - Ecli); wE.append(1 / E)
        X, y = np.array(X), np.array(y)
        w = np.array(wt)                                                    # relative errors on the cycle time
        coef = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        P[s] = {'inv_kappa': coef[0], 'tau': coef[1], 'a': coef[-1]}
        Xe, ye = np.array(Xe), np.array(ye); we = np.array(wE)                # relative errors on the energy
        ce = np.linalg.lstsq(Xe * we[:, None], ye * we, rcond=None)[0]
        P[s].update({'dP': ce[0], 'e': ce[1]})
    return P


def calibrate(D, h, P, level=1):
    """Held-out client: three a6000 windows, R50 local, DQN local (call overhead) and R50 cut0 at native."""
    t_l, _, _, W_l = D[('a6000', h, 'r50', 'local', 'native')]
    t_q = D[('a6000', h, 'dqn', 'local', 'native')][0]
    t_c, _, by_c, W_c = D[('a6000', h, 'r50', 'cut0', 'native')]
    A = np.array([[1.0, F['r50']['full']], [1.0, F['dqn']['full'] / P['eta']['dqn']]])
    t0, invR = np.linalg.solve(A, np.array([t_l, t_q])); t0 = max(t0, 0.0)
    p = P['a6000']; comm = t_c - p['tau'] - p['a'] * F['r50']['full']
    C = {'t0': t0, 'R': 1 / invR, 'P_act': W_l, 'P_com': W_c, 'B_nat': 8 * by_c / max(comm, 1e-5), 'phi': {}}
    if level >= 2:                                  # family factor: measured / predicted compute time of the probe
        for f, m in PROBE.items():
            t_m = D[('a6000', h, m, 'local', 'native')][0]
            C['phi'][f] = (F[m]['full'] * invR / P['eta'][m]) / max(t_m - t0, 1e-6)
    return C


def predict(key, by, C, P):
    s, h, m, pl, bw = key
    R = C['R'] * P['eta'][m] * C['phi'].get(FAMILY[m], 1.0); gh, gt = gfl(m, pl)
    if pl == 'local':
        t = C['t0'] + gh / R; return t, C['P_act'] * t
    p = P[s]; th = (C['t0'] + gh / R) if gh else 0.0
    tc = 8 * by * (1 / C['B_nat'] if bw == 'native' else p['inv_kappa'] / NOM[bw]) + p['tau'] + p['a'] * gt
    t = th + max(tc, 0)
    return t, C['P_act'] * th + C['P_com'] * (t - th) + p['dP'] * min(t, TAIL) + p['e'] * gt


def main():
    D = dataset(); names = S.NAMES; rows = []
    print('LOCO cost model, CV classification (7 models, all cuts, 4 bands, 2 servers); held-out client calibrated on a few a6000 windows')
    for view, level, h in [(v, l, h) for v, l in (('incr', 1), ('incr', 2), ('sys0', 2)) for h in S.CLIENTS]:
        if h == S.CLIENTS[0]:
            print('\n=== view %s, calibration level %d: %s' % (view, level, 'R50 local, DQN local, R50 cut0 native (3 windows)' if level == 1 else
                  'level 1 + MobileNetV3 and DeiT-S local, one probe per operator family (5 windows)'))
        train = [c for c in S.CLIENTS if c != h]; P = fit(D, train); C = calibrate(D, h, P, level)
        CAL = {('a6000', h, 'r50', 'local', 'native'), ('a6000', h, 'dqn', 'local', 'native'), ('a6000', h, 'r50', 'cut0', 'native')}
        if level >= 2: CAL |= {('a6000', h, m, 'local', 'native') for m in PROBE.values()}
        errE, errT, dec = [], [], []
        cells = collections.defaultdict(dict)
        for key, (t, E, by, W) in D.items():
            if key[1] != h: continue
            tp, Ep = predict(key, by, C, P)
            if view == 'sys0':                      # dedicated server: its idle power is charged to every placement
                iw = st.median(IDLE_W[key[:2]]); E, Ep = E + iw * t, Ep + iw * tp
            if key not in CAL:
                errE.append(abs(Ep - E) / E); errT.append(abs(tp - t) / t)
            s, _, m, pl, bw = key
            for b in (['native', '20M', '5M', '1M'] if pl == 'local' else [bw]):
                cells[(s, m, b)][pl] = (E, Ep)
        for (s, m, b), c in cells.items():
            if len(c) < 2 or 'local' not in c: continue
            best = min(c, key=lambda k: c[k][0]); pick = min(c, key=lambda k: c[k][1])
            lb, lp = best == 'local', pick == 'local'
            dec.append((pick == best, lb == lp, c[pick][0] / c[best][0] - 1, c['local'][0] / c[best][0] - 1,
                        (c['cut0'][0] / c[best][0] - 1) if 'cut0' in c else float('nan')))
        rows.append((h, P, C, errE, errT, dec))
        print('\nheld out: %s  (R50 %.0f GFLOP/s, call overhead %.2f ms, P_act %.1f W, P_com %.1f W, native %.0f Mbit/s)' % (names[h], C['R'], 1e3 * C['t0'], C['P_act'], C['P_com'], C['B_nat'] / 1e6))
        print('  energy error: median %.0f %%, p90 %.0f %% over %d cells; time error: median %.0f %%, p90 %.0f %%' % (
            100 * st.median(errE), 100 * np.percentile(errE, 90), len(errE), 100 * st.median(errT), 100 * np.percentile(errT, 90)))
        print('  decisions (%d server x model x band): same placement %.0f %%, same local/offload %.0f %%, energy regret median %.1f %%, mean %.1f %%, max %.0f %%' % (
            len(dec), 100 * np.mean([d[0] for d in dec]), 100 * np.mean([d[1] for d in dec]), 100 * st.median(d[2] for d in dec),
            100 * np.mean([d[2] for d in dec]), 100 * max(d[2] for d in dec)))
        print('  baselines: always local: right %.0f %%, mean regret %.0f %%; always cut0: right %.0f %%, mean regret %.0f %%' % (
            100 * np.mean([d[3] == 0 for d in dec]), 100 * np.mean([d[3] for d in dec]),
            100 * np.mean([d[4] == 0 for d in dec]), 100 * np.nanmean([d[4] for d in dec])))
    P = fit(D, S.CLIENTS)
    print('\nshared parameters fitted on all four clients:')
    for s in SERVERS:
        p = P[s]; print('  %-4s kappa %.2f, tau %.1f ms, a %.2f ms/GFLOP, dP %.1f W, e %.2f J/GFLOP' % (s, 1 / p['inv_kappa'], 1e3 * p['tau'], 1e3 * p['a'], p['dP'], p['e']))
    print('  eta (throughput relative to R50): ' + ', '.join('%s %.2f' % (m, v) for m, v in P['eta'].items()))


if __name__ == '__main__':
    main()
