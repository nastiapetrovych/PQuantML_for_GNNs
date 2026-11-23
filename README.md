# PQuantML_for_GNNs

The [training runner](src/pquant_gnn2_train.py) trains ACORN's InteractionGNN2
with PQuantML. The [CommonFramework](projects/CommonFramework) and
[PQuantML](projects/PQuantML) submodules pin the versions of both dependencies.

## Setup

Run these commands from the repo root. The requirements file installs PQuantML
from its submodule.

```sh
git submodule update --init projects/CommonFramework projects/PQuantML
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-index torch-scatter torch-cluster \
  --find-links 'https://data.pyg.org/whl/torch-2.5.0+cpu.html'
```

On Linux without CUDA, install `torch==2.5.1` from the
[PyTorch CPU index](https://download.pytorch.org/whl/cpu) before installing the
requirements. For CUDA, replace the CPU wheel URL in the last command with the
[PyG wheel URL](https://data.pyg.org/whl/) for your PyTorch and CUDA versions.
Check the CUDA version with `python -c 'import torch; print(torch.version.cuda)'`.

## Train GNN2

Start with the [ACORN GNN2 config](projects/CommonFramework/examples/CTD_2023/gnn_train.yaml).
Set `input_dir` to the directory containing your `trainset/` and `valset/`
folders. Set `data_split` to the number of graphs to load from each split.
Use zero for the test count if you have no test split.

This ACORN version expects PyG graphs with fields such as `y`, `truth_map`, and
`region`. Use graph files and checkpoints from sources you trust because ACORN
deserializes these files.

The command below loads an ACORN checkpoint and quantizes the edge decoder.
`PYTHONPATH` tells Python to use ACORN from the CommonFramework submodule.

```sh
PYTHONPATH=projects/CommonFramework python -m src.pquant_gnn2_train \
  --acorn-config /path/to/gnn_train.yaml \
  --pquant-config configs/pquant_gnn2_example.yaml \
  --checkpoint /path/to/acorn.ckpt \
  --output-dir /path/to/results \
  --blocks edge_decoder
```

Omit `--checkpoint` to train from random weights. Omit `--blocks` to convert
all supported layers. Add `--device cpu` to run on the CPU.

Set the epoch schedule in the PQuantML config under `training_parameters`.
The [example config](configs/pquant_gnn2_example.yaml) uses fixed point with
one sign bit, three integer bits, and four fractional bits. To set a layer's
precision, use its full module name in `layer_specific`, such as
`edge_decoder.0`. Graph aggregation stays in floating point. FITCompress
requires a separate adapter for PyG batches.

## Checkpoints

The runner reports edge classification metrics, saves `latest.pt` after
validation, and saves `final.pt` after the last PQuantML stage. To restore
either checkpoint, use its saved configs and block selection to rebuild the
model, then load its `state_dict`.
