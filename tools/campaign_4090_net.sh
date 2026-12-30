#!/bin/bash
# Campaign A, network part (run on the load-generator host, e.g. loadgen): closed-loop client sweeps and
# open-loop rate sweeps against load_server.py on rtx4090 (wall meter bracketed), for the five served keys. Writes JSONs in ./results_4090net/.
SRV=${SRV:-192.0.2.2}; PORT=${PORT:-6010}; REPS=${REPS:-3}; WIN=${WIN:-8}
cd "$(dirname "$0")" && mkdir -p results_4090net
run() { python3 load_gen.py --srv $SRV --port $PORT --window $WIN --ramp 2 --reps $REPS --wall ${WALL:-192.0.2.1} "$@" 2>&1 | grep -E "idle|clients|wall meter|ERR|FINE|Error"; }
echo "=== $(date) closed-loop sweeps"
run --key r50:cut0      --shape 1 3 224 224  --clients 1 2 4 8 16 32 --out results_4090net/net_r50_cut0.json
run --key r152:cut0     --shape 1 3 224 224  --clients 1 2 4 8 16 32 --out results_4090net/net_r152_cut0.json
run --key vgg:cut0      --shape 1 3 224 224  --clients 1 2 4 8 16 32 --out results_4090net/net_vgg_cut0.json
run --key r50:cut6_gap  --shape 1 2048 1 1   --clients 1 2 4 8 16 32 --out results_4090net/net_r50_cut6.json
run --key vgg:cut6_fc1  --shape 1 4096       --clients 1 2 4 8 16 32 --out results_4090net/net_vgg_cut6.json
echo "=== $(date) open-loop rate sweeps (8 connections)"
run --key r50:cut0      --shape 1 3 224 224  --clients 8 --rate 10 25 50 100 150 --out results_4090net/rate_r50_cut0.json
run --key r50:cut6_gap  --shape 1 2048 1 1   --clients 8 --rate 10 50 200 500 1000 2000 --out results_4090net/rate_r50_cut6.json
echo "=== $(date) DONE"
