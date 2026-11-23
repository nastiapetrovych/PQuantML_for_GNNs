# PQuantML_for_GNNs

The [training runner](src/pquant_gnn2_train.py) trains ACORN's InteractionGNN2
with PQuantML. The [CommonFramework](projects/CommonFramework) and
[PQuantML](projects/PQuantML) submodules pin the versions of both dependencies.

## Setup

Run these commands from the repo root. `uv` uses Python 3.11 and installs
ACORN and PQuantML from their submodules. The default setup uses CPU wheels
on Apple Silicon and x86_64 Linux.

```sh
git submodule update --init projects/CommonFramework projects/PQuantML
uv sync --locked
```

On x86_64 Linux with a driver that supports CUDA 12.4, run
`uv sync --locked --no-group cpu --group cuda`. Pass `--no-group cpu --group cuda`
to `uv run` as well so it uses the CUDA build.

## Prepare ColliderML graphs

On Linux, use the [ColliderML reader example](projects/CommonFramework/examples/Example_ColliderML/README.md)
to turn the Parquet hit and particle files into PyG events. Run ACORN's metric
learner in inference mode with a trained metric learning checkpoint to add
candidate edges. Keep `variable_with_prefix: true` in both stages so the
output uses fields such as `hit_r`, `edge_y`, and `track_to_edge_map`.

## Train GNN2

In the [ColliderML GNN2 config](configs/colliderml_gnn2.yaml), set `input_dir`
to the metric learner's output directory, which contains `trainset/` and
`valset/`. Set `data_split` to the number of graphs to load from each split.
Use zero for the test count if you have no test split.

The config uses `hit_r`, `hit_phi`, and `hit_z` as node inputs. ACORN computes
the corresponding coordinate differences for each edge. The loss gives full
weight to true edges from primary particles with at least three hits and
`pT >= 1 GeV`, and a weight of 0.1 to fake edges.
See the [feature comparison](docs/features.md) for the original ITk inputs
and other ColliderML options.

This command loads a ColliderML GNN2 checkpoint trained with those features
and quantizes the edge decoder.

```sh
uv run --locked python -m src.pquant_gnn2_train \
  --acorn-config configs/colliderml_gnn2.yaml \
  --pquant-config configs/pquant_gnn2_example.yaml \
  --checkpoint /path/to/acorn.ckpt \
  --output-dir /path/to/results \
  --blocks edge_decoder
```

Omit `--checkpoint` to train from random weights. Omit `--blocks` to convert
all supported layers. Add `--device cpu` to run on the CPU.
Use graph files and checkpoints from sources you trust because ACORN
deserializes these files.

Set the epoch schedule in the PQuantML config under `training_parameters`.
See [how PQuantML trains GNN2](docs/training.md) for the split between ACORN,
Lightning, and our training and validation functions.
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
