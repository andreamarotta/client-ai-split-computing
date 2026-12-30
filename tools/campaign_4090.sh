#!/bin/bash
# Campaign A on rtx4090 (RTX 4090), local part: loopback GPU floor for the three whole models, then the power-cap
# sweep at saturation and at 100 req/s, every window bracketed by the GW Instek at the wall (5 A range).
# Run ON rtx4090 (passwordless sudo nvidia-smi). Writes JSONs in ./results_4090/.
cd "$(dirname "$0")" && mkdir -p results_4090
PY=../venv/bin/python; REPS=${REPS:-3}; WIN=${WIN:-8}; WALL=${WALL:-192.0.2.1}
run() { $PY load_gen.py --srv 127.0.0.1 --port 6010 --window $WIN --ramp 2 --reps $REPS --wall $WALL "$@" 2>&1 | grep -E "idle|clients|wall meter|ERR|FINE|Error"; }
sudo -n nvidia-smi -pm 1 >/dev/null; sudo -n nvidia-smi -pl 450 >/dev/null; sleep 2
echo "=== $(date) GPU floor, loopback generator, PL=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
run --key r50:cut0  --shape 1 3 224 224 --clients 1 4 16 64 --out results_4090/local_r50_cut0.json
run --key r152:cut0 --shape 1 3 224 224 --clients 1 4 16 64 --out results_4090/local_r152_cut0.json
run --key vgg:cut0  --shape 1 3 224 224 --clients 1 4 16 64 --out results_4090/local_vgg_cut0.json
echo "=== $(date) power-cap sweep (r50:cut0 at saturation and at 100 req/s)"
for PL in 350 250 150; do
  sudo -n nvidia-smi -pl $PL >/dev/null && sleep 3
  echo "--- power limit $PL W: $(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
  run --key r50:cut0 --shape 1 3 224 224 --clients 64 --out results_4090/pl${PL}_r50_cut0_sat.json
  run --key r50:cut0 --shape 1 3 224 224 --clients 8 --rate 100 --out results_4090/pl${PL}_r50_cut0_100rps.json
done
sudo -n nvidia-smi -pl 450 >/dev/null
echo "=== $(date) DONE"
