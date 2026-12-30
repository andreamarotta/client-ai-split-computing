"""Campaign G: GPU power "tail" after a request, estimated from existing windows (no new measurements).
Offloaded windows at low bandwidth deliver requests to the server every dt/n seconds (0.1-60 s). For each server, the
GPU (nvidia sensor) and wall power above the block's idle are expressed as a fraction of the plateau reached with
1-6 s between requests. If after each request the GPU holds its high power state for tau seconds, the fraction is
min(1, tau / gap), so tau ~ fraction * gap once the fraction drops below 1. Excludes local, background and fixed-fps
windows and the LLM blocks. Usage: python3 gpu_tail.py"""
import json, glob, statistics as st, os
B = os.path.dirname(os.path.abspath(__file__)) + '/'
BINS = [(0, 1), (1, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 30), (30, 60)]
for srv in ['a6000', 'rtx4090']:
    pts = []
    for f in glob.glob(B + '*/tm_*_%s*_b*.json' % srv):
        if '_b8' in f or '_b9' in f:
            continue
        d = json.load(open(f)); I = d['idle']
        if 'gpu' not in I['server_sensor_J']:
            continue
        g0 = I['server_sensor_J']['gpu'] / I.get('server_dt', I['dt']); w0 = I['server_wall_W']
        for r in d['runs']:
            if r['placement'] == 'local' or r.get('bg', 0) or r.get('fps', 'max') != 'max' or not r['n']:
                continue
            g = r['server_sensor_J']['gpu'] / r.get('server_dt', r['dt'])
            pts.append((r['dt'] / r['n'], g - g0, r['server_wall_W'] - w0))
    H = [p for p in pts if 1 <= p[0] <= 6]
    dg, dw = st.median(p[1] for p in H), st.median(p[2] for p in H)
    print('%s: %d offloaded windows; plateau (1-6 s between requests, n=%d): GPU +%.1f W, wall +%.1f W over idle'
          % (srv, len(pts), len(H), dg, dw))
    for a, b in BINS:
        S = [p for p in pts if a <= p[0] < b]
        if not S:
            continue
        mg = st.median(p[0] for p in S); fg = st.median(p[1] for p in S) / dg; fw = st.median(p[2] for p in S) / dw
        print('  gap %2d-%-2d s  n=%4d  median gap %5.1f s  GPU frac %4.2f  wall frac %4.2f  tau ~ %4.1f s (GPU) %4.1f s (wall)'
              % (a, b, len(S), mg, fg, fw, min(fg, 1) * mg, min(fw, 1) * mg))
