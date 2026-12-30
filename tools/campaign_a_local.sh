#!/bin/bash
# Campaign A, local part (run ON a6000): GPU floor with a loopback generator (no link limit) for the three whole
# models, then the GPU power-cap sweep (energy proportionality) at saturation and at a fixed moderate rate.
# Requires passwordless sudo for nvidia-smi. Writes JSONs in ./results_A/.
cd "$(dirname "$0")" && mkdir -p results_A
PY=../venv/bin/python; REPS=${REPS:-3}; WIN=${WIN:-8}
run() { $PY load_gen.py --srv 127.0.0.1 --port 6010 --window $WIN --ramp 2 --reps $REPS "$@" 2>&1 | grep -E "idle|clients|ERR|FINE|Error"; }
echo "=== $(date) GPU floor, loopback generator"
run --key r50:cut0  --shape 1 3 224 224 --clients 1 4 16 64 --out results_A/local_r50_cut0.json
run --key r152:cut0 --shape 1 3 224 224 --clients 1 4 16 64 --out results_A/local_r152_cut0.json
run --key vgg:cut0  --shape 1 3 224 224 --clients 1 4 16 64 --out results_A/local_vgg_cut0.json
echo "=== $(date) power-cap sweep (r50:cut0 at saturation and at 100 req/s)"
for PL in 300 200 150 100; do
  sudo -n nvidia-smi -pl $PL >/dev/null && sleep 3
  echo "--- power limit $PL W: $(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
  run --key r50:cut0 --shape 1 3 224 224 --clients 64 --out results_A/pl${PL}_r50_cut0_sat.json
  run --key r50:cut0 --shape 1 3 224 224 --clients 8 --rate 100 --out results_A/pl${PL}_r50_cut0_100rps.json
done
sudo -n nvidia-smi -pl 300 >/dev/null
echo "=== $(date) DONE"
