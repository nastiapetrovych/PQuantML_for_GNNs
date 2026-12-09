# Layer-Wise Mixed-Precision Quantization of Graph Neural Networks for GPU-Based Track Finding at the HL-LHC
<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#data">Data</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#repository-structure">Repository Structure</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

<p align="center">
<a href="/LICENSE">
   <img src=https://img.shields.io/badge/license-MIT-blue.svg>
</a>
</p>

## About

This repository contains the code for our EPFL CS-433 (Machine Learning) ML4Science project, hosted by CERN, the Next Generation Trigger project.

We study reduced-precision inference of the Interaction Network GNN (IGNN2) edge classifier used for charged-particle track reconstruction in the GNN4ITk pipeline. Using [PQuantML](https://github.com/cern-nextgen/PQuantML), we compare:

- FP32 baseline and FP16 inference
- INT8 post-training quantization (PTQ) and quantization-aware training (QAT)
- PDP unstructured pruning (50% sparsity), alone and combined with quantization

on simulated $t\bar{t}$ events at pile-up 200 from the [ColliderML](https://huggingface.co/datasets/CERN/ColliderML-Release-1) dataset. We evaluate physics performance, such as edge efficiency, purity, fake edges, broken tracks, and latency and memory with TensorRT on an NVIDIA H100.

## Installation

Tested with Python 3.10, PyTorch 2.6 (CUDA 12.4) and TensorRT 10.13.3.9 on an NVIDIA H100 NVL. 

0. Clone the repository together with its submodules:

   ```bash
   git clone --recurse-submodules https://github.com/nastiapetrovych/PQuantML_for_GNNs.git
   cd PQuantML_for_GNNs
   ```

1. Create and activate a new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html):

   ```bash
   conda create -n pquant-gnn python=3.10
   conda activate pquant-gnn
   ```

2. Install all required packages with corresponding versions, including the two submodules:

   ```bash
   pip install -r requirements.txt
   ```

3. Install `pre-commit`:

   ```bash
   pre-commit install
   ```

PQuantML runs on the Keras 3 PyTorch backend, so set `export KERAS_BACKEND=torch` before runs.

## Data

We use the `ttbar_pu200` sample of [ColliderML Release 1](https://huggingface.co/datasets/CERN/ColliderML-Release-1). Graphs are built from the hits by the graph-construction stage of the pipeline and are not stored in this repository due to the size restrictions. That's why datasets, graphs and checkpoints are written outside git, the link will be provided in the report.

## How To Use

All stages are run with the ACORN (`acorn`) command-line interface from the `CommonFramework` submodule, one YAML config per stage:

```bash
acorn train src/configs/CONFIG_NAME.yaml
acorn infer src/configs/CONFIG_NAME.yaml
acorn eval  src/configs/CONFIG_NAME.yaml
```

Where `CONFIG_NAME` is a config from `src/configs`. Quantization and pruning are enabled through the `quantization:` and `pdp:` blocks of a training config.

## Repository Structure

```
PQuantML_for_GNNs/
├── projects/
│   ├── CommonFramework/   # ACORN (GNN4ITk) pipeline 
│   └── PQuantML/          # PQuantML library
├── src/                   # project code and configs
├── scripts/               # run scripts, benchmarks with TensorRT and plots creating
├── requirements.txt
└── README.md
```

## Credits

The repository layout, tooling, such as `pre-commit`, `flake8`, and README structure follow the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template) by Petr Grinberg.

The GNN pipeline is the [GNN4ITk CommonFramework (ACORN)](https://github.com/GNN4ITkTeam/CommonFramework), quantization and pruning use [PQuantML](https://github.com/cern-nextgen/PQuantML), and the data come from [ColliderML](https://huggingface.co/datasets/CERN/ColliderML-Release-1).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
