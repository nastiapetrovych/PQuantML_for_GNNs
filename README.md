# Layer-Wise Mixed-Precision Quantization of Graph Neural Networks for GPU-Based Track Finding at the HL-LHC

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#data">Data</a> •
  <a href="#checkpoints">Checkpoints</a> •
  <a href="#reproducing-the-results">Reproducing the results</a> •
  <a href="#repository-structure">Repository structure</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

<p align="center">
<a href="/LICENSE">
   <img src=https://img.shields.io/badge/license-MIT-blue.svg>
</a>
</p>

## About

This repository is dedicated for our EPFL CS-433 (Machine Learning) ML4Science project, hosted by CERN within the Next Generation Triggers (NGT) project.

We study reduced-precision GPU inference of the Interaction Network edge classifier (`InteractionGNN2`, hidden dimension 128, 8 message-passing iterations) of the GNN4ITk track-reconstruction pipeline. With [PQuantML](https://github.com/cern-nextgen/PQuantML) we compare:

- the FP32 baseline and FP16 inference,
- INT8 post-training quantization (PTQ) and quantization-aware training (QAT),
- a layer-wise sensitivity scan (4-bit weights and/or activations per layer and per message-passing iteration),
- TensorRT deployment on an NVIDIA H100 NVL, especially latency, memory and a per-layer profile.

The data are simulated $t\bar{t}$ events at pile-up 200 from [ColliderML](https://huggingface.co/datasets/CERN/ColliderML-Release-1).

<img width="1440" height="881" alt="image" src="https://github.com/user-attachments/assets/56717186-9842-4788-907e-eaf8b7b142b5" />


## Installation

Tested with Python 3.10, PyTorch 2.6 (CUDA 12.4) and TensorRT 10.13.3.9 on an NVIDIA H100 NVL (Linux).

0. Clone the repository together with its two submodules: our fork of the ACORN (GNN4ITk CommonFramework) pipeline with the PQuantML integration (branch `pquant-int8-qat`), and PQuantML:

   ```bash
   git clone --recurse-submodules https://github.com/nastiapetrovych/PQuantML_for_GNNs.git
   cd PQuantML_for_GNNs
   ```

1. Create and activate an environment:

   ```bash
   conda create -n pquant_gnn python=3.10
   conda activate pquant_gnn
   ```

2. Install the requirements for the project:

   ```bash
   pip install -r requirements.txt
   ```

   `tensorrt-cu12` is only needed for the deployment benchmark - `scripts/deploy`.

3. Set your paths. Copy the template, write your four folders into `env.sh`, and create the configs:

   ```bash
   cp env.example.sh env.sh
   source env.sh
   python scripts/render_configs.py
   ```

   | Variable | Folder |
   |---|---|
   | `GRAPH_DIR` | full graphs |
   | `PT800_DIR` | pT > 0.8 GeV graphs |
   | `RUN_DIR` | outputs (checkpoints, metrics, plots) |
   | `CKPT_DIR` | downloaded checkpoints |

   Run `source env.sh` again in new terminal.


## Data

| What | Where |
|---|---|
| Raw events (hits, particles) | ColliderML Release 1, `ttbar_pu200`: <https://huggingface.co/datasets/CERN/ColliderML-Release-1> |
| Full module-map graphs (100 000 events, ~24 MB/event, ~1.4M edges/event) | built within the NGT collaboration (B. Huth and D. Murnane, [arXiv:2612.25133](https://arxiv.org/abs/2612.25133)); Private access (`GRAPH_DIR`) |
| Train / validation / test split | 80 000 / 10 000 / 10 000 events: the exact file names are in [`splits/`](splits/) |
| pT > 0.8 GeV test graphs used for Table I (10 000 events, ~2 MB/event, 23 GB; in `part_00` … `part_09`, 1000 events each) | <https://cernbox.cern.ch/s/r7arq2V8isAMdgd> |
| pT > 0.8 GeV subsets: first 20 training events (PTQ calibration) and first 100 validation events (Fig. 2) | <https://cernbox.cern.ch/s/REuLgDaNf8Hxnu0> (`trainset/`, `valset/`) |

Each graph is a gzip-compressed PyTorch Geometric `Data` object (`eventN.pyg.gz`) with hit coordinates `hit_{r,phi,z,eta}`, candidate edges `edge_index` with truth labels `edge_y`, the true track segments `track_edges` and the particle information `track_particle_*`. ACORN computes the edge features ($\Delta r$, $\Delta\phi$, $\Delta z$, $\Delta\eta$, $\Delta\phi/\Delta r$, $r\Delta\phi/\Delta r$) on the fly.

**pT > 0.8 GeV graphs.** The quantization study uses graphs in which the hits of particles with $p_\mathrm{T} < 0.8$ GeV, their edges, and then isolated hits are removed (ACORN's own `handle_hard_cuts`). They are made once from the full graphs, in chunks of 1000 events (CPU only):

```bash
for c in $(seq 0 79); do bash scripts/run/pt800.sh precut trainset $c; done
for c in $(seq 0 9);  do bash scripts/run/pt800.sh precut valset $c; bash scripts/run/pt800.sh precut testset $c; done
```

This writes `$PT800_DIR/{trainset,valset,testset}` (mean 2.2·10⁴ hits and 4.1·10⁴ edges per event) and per-event statistics in `$PT800_DIR/stats`. To only evaluate the shared checkpoints, without the full graphs: download the [test set](https://cernbox.cern.ch/s/r7arq2V8isAMdgd) into `$PT800_DIR/testset` and the two folders of the [subsets](https://cernbox.cern.ch/s/REuLgDaNf8Hxnu0) into `$PT800_DIR/trainset` and `$PT800_DIR/valset` (PTQ calibrates its activation ranges on the first 20 training events, the TensorRT benchmark reads one of them, and Fig. 2 uses the first 100 validation events).

To download the test set from the command line (ACORN also reads the events inside the `part_*` folders):

```bash
mkdir -p $PT800_DIR/testset
sort splits/testset.txt | awk '{printf "part_%02d/%s\n", int((NR-1)/1000), $0}' | while read f; do
  mkdir -p $PT800_DIR/testset/$(dirname $f)
  curl -sf -o $PT800_DIR/testset/$f https://cernbox.cern.ch/remote.php/dav/public-files/r7arq2V8isAMdgd/$f
done
```

## Checkpoints

Download the four files and `SHA256SUMS` from <https://cernbox.cern.ch/s/KV6pxgwZQAlIUrx> into `$CKPT_DIR`. They are PyTorch Lightning checkpoints of ACORN's `InteractionGNN2` (the INT8 ones contain the PQuantML quantizer state) and load with `acorn infer/eval ... -c <file>`.

| File | Model | Used for | SHA-256 |
|---|---|---|---|
| `pt800_fp32.ckpt` | FP32, pT > 0.8 GeV graphs, epoch 19 of 20 | Table I, FP16/PTQ, Tables II–III | `a415d770cbbb402894e6582e82dd5abbf02be57fcf321aab2b54604e7cabfdc5` |
| `pt800_int8_qat.ckpt` | INT8 QAT, last of the three QAT stages | Table I, Fig. 2, Tables II–III | `1c4ff146b17bd945857269a0beef02316bc9ba4da5dce4ee28cfca13e7c064f0` |
| `full_fp32.ckpt` | FP32, full events, epoch 9 of 10 | full-event latency, track reconstruction | `334f66a9213dd981405e065e659363b34b7854163a1b5deb84e81b3df9c990f8` |
| `full_int8_qat.ckpt` | INT8 QAT, full events, fine-tuned 3 epochs on 10k events from the epoch-5 FP32 model | track reconstruction | `d0e596bee3ea4e14f498aa662c878ef93040339b5cb5aa66717c260e2245389d` |

Check them with `sha256sum -c SHA256SUMS` in `$CKPT_DIR`. The run scripts take the newest `best-*.ckpt` of your own run if there is one, else these files; set `FP32_CKPT=...` or `QAT_CKPT=...` to choose.

## Reproducing the results

All steps run on one NVIDIA H100 NVL, 94 GB, with output directory at`$RUN_DIR`.

### pT > 0.8 GeV graphs

```bash
bash scripts/run/pt800.sh train        # FP32 baseline: 20 epochs, AdamW, lr 5e-4 
bash scripts/run/pt800.sh qat1         # INT8 PTQ metrics + QAT stage 1: 6 epochs, lr 2e-5
bash scripts/run/pt800.sh qat2         # QAT stage 2: 6 epochs, lr 1e-5
bash scripts/run/pt800.sh qat3         # QAT stage 3: 3 epochs, lr 1e-5
bash scripts/run/pt800.sh physics      # Table I: FP32 / PTQ / QAT on the 10k test events
bash scripts/run/pt800.sh sensitivity  # Fig. 2: one component/layer at a time: INT8 PTQ, FP16, W4/A4/W4A4 on the QAT model with 100 val events
bash scripts/run/pt800.sh sensitivity-aggr  # per-layer scan with recalibrated ranges and 4-bit/FP16 aggregation (1000 val events)
bash scripts/run/pt800.sh bench        # Tables II-III: TensorRT FP32 / FP16 / INT8 (+ split network), per-layer profile
```

With the shared checkpoints, skip the four training steps and start at `physics`.

| Result | Command | Output |
|---|---|---|
| Table I (edge classification) | `pt800.sh physics` | `$RUN_DIR/pt800/physics_full/metrics.json`, `$RUN_DIR/pt800/counts/summary.json` |
| Fig. 2 (sensitivity map) | `pt800.sh sensitivity` | `$RUN_DIR/pt800/sensitivity_runs/*/sensitivity.csv`, `sensitivity_map.pdf` (details: [`scripts/eval/sensitivity/README.md`](scripts/eval/sensitivity/README.md)) |
| Tables II–III, pT > 0.8 GeV columns | `pt800.sh bench` | `$RUN_DIR/pt800/deploy_bench/{bench.json,profile_summary.json}` |

The quantization recipe is set in the `quantization:` block of the QAT configs (`configs/pt800/gnn_qat_int8_*.yaml`): 8-bit weights per output channel, 8-bit inputs per tensor, 16-bit biases, inputs of the first encoder layers and LayerNorm/aggregation in floating point.

### Full events: latency and track reconstruction

```bash
bash scripts/run/full_events.sh train   # FP32 on all 80k training events, 10 epochs (~15 h/epoch)
bash scripts/run/full_events.sh qat     # INT8 QAT fine-tuning on 10k events, 3 epochs
bash scripts/run/full_events.sh bench   # Tables II-III, full-event columns
bash scripts/run/full_events.sh track $CKPT_DIR/full_fp32.ckpt fp32
bash scripts/run/full_events.sh track $CKPT_DIR/full_int8_qat.ckpt int8_qat
```

`track` scores the first 1000 test events, builds track candidates (connected components + walkthrough) and matches them to particles; the summary is in `$RUN_DIR/full_events/tb_<tag>/track/results_summary_ATLAS.txt`. On 1000 test events we obtain:

| Model | Track efficiency | Fake rate | Duplicate rate |
|---|---|---|---|
| FP32 (`full_fp32.ckpt`) | 0.933 | 0.015 | 0.004 |
| INT8 QAT (`full_int8_qat.ckpt`) | 0.932 | 0.028 | 0.004 |

The INT8 QAT model was fine-tuned from the epoch-5 FP32 model, the FP32 row is the final (epoch-9) model. Latency does not depend on the weight values, so `bench` can be run with any checkpoint of the right architecture.

### Figures

The figures are made from the outputs above:

```bash
mkdir -p $RUN_DIR/figures
python scripts/plot_physics_figure.py     --hists $RUN_DIR/pt800/physics_full/hists.npz --splits testset --out $RUN_DIR/figures/physics_eff.pdf
python scripts/eval/sensitivity/make_sensitivity_map.py $RUN_DIR/pt800/sensitivity_runs $RUN_DIR/figures/sensitivity_map   # Fig. 2
python scripts/plot_sensitivity_figure.py --csv $RUN_DIR/pt800/sensitivity/sensitivity.csv --out $RUN_DIR/figures/sensitivity.pdf   # per-layer + aggregation (sensitivity-aggr)
python scripts/plot_latency_figure.py     --pt800 $RUN_DIR/pt800/deploy_bench --nocut $RUN_DIR/full_events/deploy_bench --out $RUN_DIR/figures/latency.pdf
python scripts/plot_training_curves.py --extract --data $RUN_DIR/figures/training_curves.json --out $RUN_DIR/figures/training_curves.pdf
```

### Pruning (not in the report)

`configs/pruning/` contains PQuantML PDP runs (50 % unstructured sparsity; FP32, FP16 and INT8) on full events. They did not finish within the project and no result of them is reported.

## Repository structure

```
PQuantML_for_GNNs/
├── projects/
│   ├── CommonFramework/   # ACORN fork (branch pquant-int8-qat): PQuantML layers, QAT/PTQ, PDP pruning, export
│   └── PQuantML/          # PQuantML library (commit 136a347)
├── configs/               # ACORN configs with ${GRAPH_DIR} / ${PT800_DIR} / ${RUN_DIR}
│   ├── pt800/             #   pT > 0.8 GeV: FP32 training, QAT stages 1-3, inference / evaluation
│   ├── full_events/       #   full events: FP32 training, QAT fine-tuning, track-building templates
│   └── pruning/           #   PDP pruning runs (not in the report)
├── splits/                # train / val / test file lists (80k / 10k / 10k events)
├── scripts/
│   ├── render_configs.py  # fills the path variables -> configs/local/
│   ├── run/               # pt800.sh, full_events.sh: every step of the study
│   ├── data/              # precut_modulemap.py: pT > 0.8 GeV graphs
│   ├── eval/              # physics metrics, broken tracks; sensitivity/ = Fig. 2 scan and map
│   ├── deploy/            # ONNX export + TensorRT benchmark, per-layer profile
│   └── plot_*.py          # figures
├── env.example.sh
├── requirements.txt
└── README.md
```

The PQuantML integration itself is in the ACORN fork: `acorn/core/quantization_utils.py` (PQuantML layers, calibration, PTQ/QAT, per-layer bit overrides, PDP pruning) and the `InteractionGNN2` model (`acorn/stages/edge_classifier/models/interaction_gnn.py`).

## Credits

The repository layout, tooling (`pre-commit`, `flake8`) and README structure follow the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template) by Petr Grinberg.

The GNN pipeline is the [GNN4ITk CommonFramework (ACORN)](https://github.com/GNN4ITkTeam/CommonFramework), quantization and pruning use [PQuantML](https://github.com/cern-nextgen/PQuantML), the data come from [ColliderML](https://huggingface.co/datasets/CERN/ColliderML-Release-1), and the module-map graphs were produced within the NGT project.

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
