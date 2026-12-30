# Rethinking AI Split Computing in the Client-AI Era: measurements, scripts, and figures

This repository contains the measurements, the analysis scripts, and the figures of the paper
*"Rethinking AI Split Computing in the Client-AI Era: System-Wide Energy Accounting and Load-Aware Orchestration"*.

Every inference is metered at the wall socket on both sides of the split, i.e., on the client and on the edge server,
over the same windows. The repository holds the raw windows, the scripts that turn them into the numbers, tables, and
figures of the paper, and the tools that were used to run the measurements.

## Platforms

Folders, file names, and keys use the following names.

| Name in the repository | Platform | Role |
|---|---|---|
| `celeron`, `cel` | Mini PC, Intel Celeron N5105 | CPU-only client |
| `rpi4`, `pi` | Raspberry Pi 4 | CPU-only client |
| `jetson`, `jet` | Jetson Orin Nano Super | client-AI device (GPU, TensorRT) |
| `aipc`, `ai` | AI PC, Intel Core Ultra 9 288V | client-AI device (NPU, OpenVINO) |
| `rtx4090` | workstation with an RTX 4090 | edge server |
| `a6000` | workstation with an RTX A6000 | edge server |

Host names, user names, and network addresses of the laboratory have been replaced: addresses of the form `192.0.2.x`
are placeholders, and the serial numbers of the power analyzers are masked.

## Content

```
data/twometer/        placement campaign (client and edge metered at the wall) and its analysis
  celeron/ rpi4/ jetson/ aipc/     one folder per client: tm_<client>_<edge>_<block>.json
  series_summary.py                loads the windows and computes the energy under the three accounting perimeters
  cost_model_loco.py               cost model, calibration with three or five windows, validation on held-out clients
  gpu_tail.py                      hold of the edge GPU after a request
  codec_*.py                       tensor compression at the cut
  rep_dispersion.py                dispersion across the repetitions of a window
  policy_sim.py, policy_ext.py     trace-driven evaluation of the placement policies and of the offline optimum
  policy_ext_summary.py, policy_ext_table.py, edge_model_check.py
  *.txt, policy_*.json             outputs of the scripts above, as used in the paper
data/campaign_A/      edge under load, RTX A6000 (on-board sensors)
data/campaign_4090/   edge under load, RTX 4090 (on-board sensors and wall meter)
data/campaign_C/      accuracy of the codecs at the cut
figs/src/             scripts of the figures; figs/*.pdf and figs/tables/*.tex are their outputs
tools/                measurement tools: inference server, load generator, client windows, power-analyzer driver,
                      model export, language-model runner (tools/llm/), reference implementation of the orchestrator
```

### Blocks of the placement campaign

| Block | Workloads | Uplinks |
|---|---|---|
| `b1` | ResNet-50, ResNet-152, VGG-19 | 1 Gb/s, 20, 5, 1 Mb/s |
| `b4` | MobileNetV3, EfficientNet-B0, DeiT-S, DQN | 1 Gb/s, 20, 5, 1 Mb/s |
| `b5` | YOLOv8n, YOLOv8s | 1 Gb/s, 20, 5, 1 Mb/s |
| `b6` | DeepLabV3 | 1 Gb/s, 20, 5, 1 Mb/s |
| `b7` | Whisper tiny.en, base.en | 1 Gb/s, 20, 5, 1 Mb/s |
| `b8` | Qwen2.5-0.5B, Qwen2.5-1.5B | 1 Gb/s, 20, 5, 1 Mb/s |
| `b9` | SmolVLM-500M | 1 Gb/s, 20, 5, 1 Mb/s |
| `c1` | ResNet-50, VGG-19, DeiT-S with FP16, INT8, INT8+zlib at the cut | 1 Gb/s, 20, 5, 1 Mb/s |

Files with a suffix (`b1b`, `b4c`, `_r2`, `_r3`, `_rr`, `_cr05`) are repetitions or re-runs of part of a block;
`series_summary.py` states which files are used.

Each file has an `idle` window, measured at the start of the block, and a list of `runs`. A run is one window:
model, placement (`local`, `cut0` = full offload, `cut1`...), uplink (`native` = 1 Gb/s), number of inferences `n`,
duration `dt`, and the energy of client and edge at the wall (`client_wall_J`, `server_wall_J`), together with the
readings of the on-board sensors and the bytes exchanged per inference.

## Reproducing the results

Python 3.10 or later with `numpy` and `matplotlib`.

```bash
cd data/twometer
python cost_model_loco.py          # cost model and its validation
python rep_dispersion.py           # repeatability of the windows
python edge_model_check.py         # edge model against the load campaign
python policy_ext.py               # trace-driven evaluation, 96 scenarios per setting (several minutes)
python policy_ext.py lat           # variants that are run apart: lat, edge, state
python policy_ext_summary.py       # numbers quoted in the paper
python policy_ext_table.py         # robustness table
cd ../../figs/src
python journal_figs.py             # figures and tables
python fig_arch_journal.py ../j_arch.pdf
python fig_orch.py ../j_orch.pdf
```

| Figure or table of the paper | File |
|---|---|
| Fig. 1, reference architecture | `figs/j_arch.pdf` |
| Fig. 2, orchestration architecture | `figs/j_orch.pdf` |
| Fig. 3, placement map | `figs/j_placement_map.pdf` |
| Fig. 4, language and vision-language models | `figs/j_llm.pdf` |
| Fig. 5, edge under load | `figs/j_edge_load.pdf` |
| Fig. 6, GPU tail | `figs/j_gpu_tail.pdf` |
| Fig. 7, compression at the cut | `figs/j_codec.pdf` |
| Fig. 8, evaluation of the load-aware placement | `figs/j_policy_pop.pdf` |
| Robustness of the load-aware rule | `figs/tables/policy_sens.tex` |

`figs/j_loco.pdf`, `figs/j_energy_band.pdf`, `figs/j_policy.pdf`, and the other tables are additional outputs of the
same scripts that are not shown in the paper.

## What is not included

The inputs and the models are not redistributed. Classification uses Imagenette, detection and segmentation use COCO,
and speech recognition uses LibriSpeech; `tools/prep_imagenette.py`, the `tools/export_*.py` scripts, and
`tools/llm/fetch_models.sh` obtain or export what the measurements need.

`tools/orch_proto.py` and `tools/orch_run.py` are a reference implementation of the placement agents and of the
orchestrator. It passes its self-test with stub components (`python tools/orch_run.py --selftest`); the evaluation in
the paper is trace-driven and does not use it.

## License

The source code (`.py` and `.sh` files) is released under the MIT License, see `LICENSE`. The measurements, the outputs
of the analysis, the tables, and the figures (`.json`, `.txt`, `.tex`, and `.pdf` files) are released under the Creative
Commons Attribution 4.0 International License, see `DATA-CC-BY-4.0.md`. If you use this material, please cite the paper.
