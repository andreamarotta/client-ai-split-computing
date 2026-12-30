"""Campaign C projection: tensor compression on the pairs that were not measured with codecs.

From a measured fp32 window (energy E32, incremental accounting) the codec window is projected as
    E_c = E32 x  model(bytes_c, t_enc,c) / model(bytes32, 0)
with the cost model of cost_model_loco (client compute, transfer, encoding at P_act, server above idle for at most the
16 s GPU tail per request). P_act, P_com, B (native link of the client, or kappa x nominal when shaped) and dP_S come from cost_model_loco
(level-2 calibration, shared parameters fitted on all four clients). bytes_c: offline payload per model, cut and codec
(data/campaign_C/codec_acc.json). t_enc,c = raw MB x encoding cost per MB, measured on the Celeron and the Jetson
(native windows of the C rounds: fp16 3.6, int8 4.2, int8z 13.5 ms/MB on both); assumed x2 on the Pi (slower CPU)
and x0.5 on the AI PC (faster CPU).
1) Validation: project the codec windows of the two measured C rounds from their own fp32 windows.
2) Projection on all 8 pairs (campaign G b1/b4, r50/vgg/deits, every cut, 4 bands): best codec per cut, energy
   saving of the best offloaded split, and whether the placement decision (local vs offload) changes.
Usage: ../../.venv-export/bin/python codec_projection.py"""
import json, statistics as st, collections, os
import numpy as np
import cost_model_loco as M
import series_summary as S

B = os.path.dirname(os.path.abspath(__file__)) + '/'
ENC = {'fp32': 0.0, 'fp16': 3.6e-3, 'int8': 4.2e-3, 'int8z': 13.5e-3}          # s per raw MB
CPU = {'cel': 1.0, 'jet': 1.0, 'pi': 2.0, 'ai': 0.5}
ACC = collections.defaultdict(dict)
for r in json.load(open(B + '../campaign_C/codec_acc.json')): ACC[(r['model'], r['cut'])][r['codec']] = r['bytes']
CODECS = ['fp32', 'fp16', 'int8', 'int8z']

D = M.dataset(); P = M.fit(D, S.CLIENTS); CAL = {h: M.calibrate(D, h, P, 2) for h in S.CLIENTS}


def link(h, s, bw):
    return CAL[h]['B_nat'] if bw == 'native' else M.NOM[bw] / P[s]['inv_kappa']


def model_E(h, s, m, pl, bw, by, t_enc):
    """cost_model_loco.predict with the payload 'by' and an extra encoding time on the client."""
    C, p = CAL[h], P[s]; gh, gt = M.gfl(m, pl)
    th = ((C['t0'] + gh / (C['R'] * P['eta'][m] * C['phi'].get(M.FAMILY[m], 1.0))) if gh else 0.0) + t_enc
    tc = max(8 * by / link(h, s, bw) + p['tau'] + p['a'] * gt, 0.0); t = th + tc
    return C['P_act'] * th + C['P_com'] * tc + p['dP'] * min(t, M.TAIL) + p['e'] * gt


def project(E32, h, s, bw, b32, bc, codec, m, pl):
    """Measured fp32 energy x model ratio codec / fp32."""
    t_enc = ENC[codec] * CPU[h] * b32 / 1e6
    return E32 * model_E(h, s, m, pl, bw, bc, t_enc) / model_E(h, s, m, pl, bw, b32, 0.0)


def validate():
    print('1) validation on the measured C rounds (codec energy projected from the fp32 window of the same session)')
    for h, f in [('cel', 'celeron/tm_cel_a6000_c1.json'), ('jet', 'jetson/tm_jet_a6000_c1.json')]:
        d = json.load(open(B + f)); idle = d['idle']['server_wall_W']; agg = collections.defaultdict(list)
        for r in d['runs']:
            if r['placement'] == 'local': continue
            agg[(r['model'], r['placement'], r['bw'], r['codec'])].append((S.energy(r, idle, 'incr'), r['bytes_up_per_inf']))
        med = {k: (st.median(x[0] for x in v), st.median(x[1] for x in v)) for k, v in agg.items()}
        err = collections.defaultdict(list)
        for (m, pl, bw, c), (E, by) in med.items():
            if c == 'fp32': continue
            E32, b32 = med[(m, pl, bw, 'fp32')]
            Ep = project(E32, h, 'a6000', bw, b32, by, c, m, pl); err[bw].append(abs(Ep - E) / E)
        print('  %-17s ' % S.NAMES[h] + '  '.join('%s: median %.0f %% p90 %.0f %%' % (bw, 100 * st.median(v), 100 * np.percentile(v, 90)) for bw, v in err.items()))


def projection():
    print('\n2) projection on all pairs: best offloaded split with fp32 vs with the best codec per cut; local; decision')
    print('%-4s %-17s %-6s %-6s | %8s %-13s | %8s %-13s %-5s | %7s | %s' % ('srv', 'client', 'model', 'band', 'fp32 J', 'split', 'codec J', 'split', 'codec', 'local J', 'decision'))
    flips = tot = 0; save = []
    for s in M.SERVERS:
        for h in S.CLIENTS:
            for m in ['r50', 'vgg', 'deits']:
                loc = D.get((s, h, m, 'local', 'native'))
                for bw in ['native', '20M', '5M', '1M']:
                    cuts = [k[3] for k in D if k[:3] == (s, h, m) and k[4] == bw and k[3] != 'local']
                    if not cuts or not loc: continue
                    b32 = {pl: (ACC[(m, pl)]['fp32'] if (m, pl) in ACC else D[(s, h, m, pl, bw)][2]) for pl in cuts}
                    best32 = min(cuts, key=lambda pl: D[(s, h, m, pl, bw)][1])
                    opts = [(project(D[(s, h, m, pl, bw)][1], h, s, bw, b32[pl], ACC[(m, pl)][c], c, m, pl), pl, c)
                            for pl in cuts for c in CODECS if (m, pl) in ACC] + [(D[(s, h, m, pl, bw)][1], pl, 'fp32') for pl in cuts]
                    Ec, plc, cc = min(opts); E32 = D[(s, h, m, best32, bw)][1]
                    w32, wc = E32 < loc[1], Ec < loc[1]; tot += 1; flips += w32 != wc; save.append(Ec / E32)
                    print('%-4s %-17s %-6s %-6s | %8.2f %-13s | %8.2f %-13s %-5s | %7.2f | %s' % (
                        s, S.NAMES[h], m, bw, E32, best32, Ec, plc, cc, loc[1],
                        ('OFF' if w32 else 'loc') + (' -> ' + ('OFF' if wc else 'loc') + '  FLIP' if w32 != wc else '')))
    print('\n%d of %d cells change decision with compression; best offload energy with codec / fp32: median %.2f, min %.2f'
          % (flips, tot, st.median(save), min(save)))


if __name__ == '__main__':
    validate(); projection()
