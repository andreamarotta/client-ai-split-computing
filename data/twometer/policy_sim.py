"""Trace-driven evaluation of placement policies for a population of mixed clients sharing one edge.

Population: n clients per class (Celeron, Pi 4, Jetson, AI PC), each issuing ResNet-50 (or another classification
model) requests as a Poisson process (or bursty on/off), each on its own uplink drawn from {1 Gb/s, 20, 5 Mb/s}.
Per-request costs are MEASURED (campaign G medians for that client, edge, model, placement and band): cycle time t
and client wall power W. Edge energy is simulated with the GPU-tail model fitted on the same data: every request that
reaches the edge keeps it in its high-power state (dP_s above idle) until 16 s after it arrives, plus e_s per tail
GFLOP; overlapping holds are counted once. Client energy is counted above the client's idle power ((W - P_idle) t),
since every client idles for the rest of the horizon whatever the policy. The edge's idle power is the same for every
policy and is left out (incremental accounting).
Policies, each choosing a placement per request among local and the measured cuts:
  local      always local
  offload    always full offload (cut0)
  client     client-only (Neurosurgeon-style): minimum client energy
  static     load-oblivious system-wide: minimum measured incremental energy of back-to-back operation (what the
             cost model of Section V recommends per client, edge, model and band)
  aware      load-aware threshold rule: keep the edge 'warm' only while the offload candidates save more energy per
             second than the edge's hold power. For each request, its saving if the edge were already warm is
             s = E_local - (E_client,off + e_s G_tail) with the client's best cut; over the last 30 s (causal
             estimate) the savings rate R = sum(s > 0) / 30 s. If R > dP_s, candidates offload (and keep the edge
             warm); otherwise every request runs locally and the edge cools down.
  greedy     myopic marginal cost: client energy + the extension of the edge's hold that this request alone
             would cause + e_s G_tail (never warms a cold edge: shown as a negative example)
  oracle     offline optimum over the same choices as the load-aware rule (local, or the client's best cut), with
             all arrivals known in advance: the subset of requests to offload that maximizes
             sum(s) - dP_s * |union of the 16 s holds|, by dynamic programming over the requests sorted by their
             arrival at the edge (see oracle()). A reference for the rule, not a deployable policy.
Usage: ../../.venv-export/bin/python policy_sim.py"""
import json, math, collections, os, statistics as st
import numpy as np
import cost_model_loco as M
import series_summary as S

B = os.path.dirname(os.path.abspath(__file__)) + '/'
D = M.dataset(); P = M.fit(D, S.CLIENTS)
IDLE_CL = {h: st.median(json.load(open(B + S.path(s, h, 'b1')))['idle']['client_wall_W'] for s in M.SERVERS) for h in S.CLIENTS}
TAIL = M.TAIL
POL = ['local', 'offload', 'client', 'static', 'aware', 'greedy', 'oracle']
WIN = 30.0


def options(h, s, m, bw):
    """Placements available to client h: (name, t, client J above idle, measured incremental J, tail GFLOPs)."""
    out = []
    for (s2, h2, m2, pl, b2), (t, E, by, W) in D.items():
        if (s2, h2, m2) != (s, h, m): continue
        if pl == 'local' and b2 == 'native' or pl != 'local' and b2 == bw:
            out.append((pl, t, max(W - IDLE_CL[h], 0.0) * t, E, M.gfl(m, pl)[1]))
    return out


def oracle(arr, s, dP, tail=None):
    """Offline optimum of  max_S  sum_{k in S} s_k - dP * |U_{k in S} [arr_k, arr_k + tail]|  (s_k > 0).
    With equal hold lengths the union of a chosen set, sorted by arrival, measures tail + sum(min(tail, gap)), so
    f(j) = s_j + max(-dP*tail, max_{p<j} f(p) - dP*min(tail, arr_j - arr_p)) is the best value of a set ending in j.
    Among the predecessors closer than tail the latest dominates (savings are positive), and for the farther ones
    the term is f(p) - dP*tail: one pass with a running maximum. Returns the set of chosen indices (into arr)."""
    tail = TAIL if tail is None else tail
    order = sorted(range(len(arr)), key=lambda k: arr[k]); m = len(order)
    if not m: return set()
    hold = dP * tail; f = [0.0] * m; back = [-1] * m; best = -1e300; bi = -1; prev_a = 0.0
    for j, k in enumerate(order):
        a = arr[k]; v = -hold; b = -1
        if j:
            if best - hold > v: v = best - hold; b = bi
            g = a - prev_a; w = f[j - 1] - dP * (g if g < tail else tail)
            if w > v: v = w; b = j - 1
        f[j] = s[k] + v; back[j] = b; prev_a = a
        if f[j] > best: best = f[j]; bi = j
    chosen = set()
    if best > 0:
        j = bi
        while j >= 0: chosen.add(order[j]); j = back[j]
    return chosen


def simulate(s, m, n_per, rate, bands, seed, horizon=3600.0, bursty=False):
    rng = np.random.default_rng(seed)
    clients = [(h, bands[rng.integers(len(bands))]) for h in S.CLIENTS for _ in range(n_per)]
    opts = [options(h, s, m, bw) for h, bw in clients]
    ev = []
    for i, _ in enumerate(clients):
        t = rng.exponential(1 / rate)
        while t < horizon:
            on = (not bursty) or (int(t // 60) % 4 == 0)              # bursty: active 1 minute out of 4, 4x rate
            if on: ev.append((t, i))
            t += rng.exponential(1 / (rate * (4 if bursty else 1)))
    ev.sort()
    p = P[s]; res = {}
    p0 = P[s]
    sav = []                                                               # saving if the edge were warm, best cut
    for o in opts:
        loc = next(x for x in o if x[0] == 'local'); off = [x for x in o if x[0] != 'local']
        b = min(off, key=lambda x: x[2] + p0['e'] * x[4])
        sav.append((max(loc[2] - (b[2] + p0['e'] * b[4]), 0.0), b))
    cand = [k for k, (t0, i) in enumerate(ev) if sav[i][0] > 0]          # requests that would save on a warm edge
    pick = oracle([ev[k][0] + sav[ev[k][1]][1][1] for k in cand], [sav[ev[k][1]][0] for k in cand], p0['dP'])
    opt = {cand[j] for j in pick}
    for pol in POL:
        high_end = -1e9; Ecl = Ee = 0.0; lat = []; n_off = 0; hist = collections.deque(); Rsum = 0.0
        for k_ev, (t0, i) in enumerate(ev):
            if pol == 'aware':
                hist.append((t0, sav[i][0])); Rsum += sav[i][0]
                while hist and hist[0][0] < t0 - WIN: Rsum -= hist.popleft()[1]
            o = opts[i]
            if pol == 'local': c = next(x for x in o if x[0] == 'local')
            elif pol == 'offload': c = next(x for x in o if x[0] == 'cut0')
            elif pol == 'client': c = min(o, key=lambda x: x[2])
            elif pol == 'static': c = min(o, key=lambda x: x[3])
            elif pol == 'aware':
                c = sav[i][1] if (sav[i][0] > 0 and Rsum / WIN > p['dP']) else next(x for x in o if x[0] == 'local')
            elif pol == 'oracle':
                c = sav[i][1] if k_ev in opt else next(x for x in o if x[0] == 'local')
            else:
                def marg(x):
                    if x[0] == 'local': return x[2]
                    ts = t0 + x[1]                                         # the request reaches the edge within its cycle
                    ext = max(0.0, ts + TAIL - max(high_end, ts))
                    return x[2] + p['dP'] * ext + p['e'] * x[4]
                c = min(o, key=marg)
            Ecl += c[2]; lat.append(c[1])
            if c[0] != 'local':
                ts = t0 + c[1]; n_off += 1
                Ee += p['dP'] * max(0.0, ts + TAIL - max(high_end, ts)) + p['e'] * c[4]
                high_end = max(high_end, ts + TAIL)
        n = max(len(ev), 1)
        res[pol] = {'J_req': (Ecl + Ee) / n, 'cl_J_req': Ecl / n, 'edge_J_req': Ee / n, 'off_frac': n_off / n,
                    'lat_ms': 1e3 * float(np.mean(lat)) if lat else 0.0}
    return res, len(ev)


def main():
    rates = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]          # per client [req/s]
    n_per = 5; out = {}
    for s in M.SERVERS:
        for bursty in (False, True):
            for bset, bname in ((['native', '20M', '5M'], 'mixed'), (['native'], 'gigabit')):
                key = '%s/%s/%s' % (s, 'bursty' if bursty else 'poisson', bname)
                rows = []
                for r in rates:
                    acc = collections.defaultdict(list)
                    for seed in range(3):
                        res, n = simulate(s, 'r50', n_per, r, bset, seed, bursty=bursty)
                        for pol, v in res.items(): acc[pol].append(v)
                    rows.append({'rate_total': 4 * n_per * r, **{pol: {k: float(np.mean([v[k] for v in acc[pol]])) for k in acc[pol][0]} for pol in POL}})
                out[key] = rows
                print('\n%s  (20 clients, ResNet-50; J/request above idle = clients + edge; [offloaded share])' % key)
                print('%9s | ' % 'agg req/s' + ' | '.join('%-16s' % pol for pol in POL))
                for row in rows:
                    print('%9.2f | ' % row['rate_total'] + ' | '.join('%7.2f [%3.0f%%]  ' % (row[pol]['J_req'], 100 * row[pol]['off_frac']) for pol in POL))
    json.dump(out, open(B + 'policy_sim.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
