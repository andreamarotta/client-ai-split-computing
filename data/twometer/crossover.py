"""Large-model crossover from the fitted cost model (no new measurements): for a dense CNN of G GFLOPs (operator
efficiency of ResNet-50, eta = 1) with a 224x224 fp32 input (cut0, 602 kB up + 4 kB down), the G* above which
offloading the whole model (cut0) costs less energy than running it locally, per client, server and band.
  local:   t = t0_h + G / R_h                         E = P_act * t   (+ P_idle,S * t in the sys0 view)
  offload: t = 8 * bytes / B + tau_S + a_S * G         E = P_com * t + dP_S * min(t, 16 s) + e_S * G
Parameters from cost_model_loco (shared fit on all four clients, level-2 calibration). The crossover exists only if
the client's energy per GFLOP (P_act / R_h) exceeds the server's (e_S + a_S * (P_com + dP_S)). Reference points:
ResNet-50 7.7, ResNet-152 22.6, VGG-19 39.3 GFLOPs; ViT-L/16 ~123, ConvNeXt-L ~69 (2 x MACs).
Usage: ../../.venv-export/bin/python crossover.py"""
import numpy as np
import cost_model_loco as M
import series_summary as S

D = M.dataset(); P = M.fit(D, S.CLIENTS); CAL = {h: M.calibrate(D, h, P, 2) for h in S.CLIENTS}
IDLE = {s: np.median([S.runs(S.path(s, h, 'b1'))[1] for h in S.CLIENTS]) for s in M.SERVERS}
BYTES = 602112 + 4000


def crossover(h, s, bw, view):
    C, p = CAL[h], P[s]
    B = C['B_nat'] if bw == 'native' else M.NOM[bw] / p['inv_kappa']
    loc_slope = (C['P_act'] + (IDLE[s] if view == 'sys0' else 0)) / C['R']      # J per GFLOP, local
    loc_0 = (C['P_act'] + (IDLE[s] if view == 'sys0' else 0)) * C['t0']
    for G in np.arange(0.05, 2000, 0.05):                                          # E_off is piecewise (16 s tail cap)
        t = 8 * BYTES / B + p['tau'] + p['a'] * G
        Eoff = C['P_com'] * t + p['dP'] * min(t, M.TAIL) + p['e'] * G
        if loc_0 + loc_slope * G >= Eoff: return G, loc_slope
    return float('inf'), loc_slope


def main():
    print('crossover G* [GFLOPs] above which offloading the whole model (cut0) beats local; client J/GFLOP in brackets')
    for view in ('incr', 'sys0'):
        print('\nview %s (%s)' % (view, 'local = client only' if view == 'incr' else 'local also pays the server idle power'))
        print('%-4s %-6s | ' % ('srv', 'band') + ' | '.join('%-24s' % S.NAMES[h] for h in S.CLIENTS))
        for s in M.SERVERS:
            for bw in ['native', '20M', '5M', '1M']:
                cells = []
                for h in S.CLIENTS:
                    G, sl = crossover(h, s, bw, view)
                    cells.append('%-24s' % ('%8s  (%.1f mJ/GF)' % ('none' if G == float('inf') else '%.0f' % G, 1e3 * sl)))
                print('%-4s %-6s | ' % (s, bw) + ' | '.join(cells))
    for s in M.SERVERS:
        print('server %s: e %.0f mJ/GFLOP + a %.2f ms/GFLOP, dP %.0f W, idle %.0f W' % (s, 1e3 * P[s]['e'], 1e3 * P[s]['a'], P[s]['dP'], IDLE[s]))


if __name__ == '__main__':
    main()
