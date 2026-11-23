# GNN2 features for CTD 2023 and ColliderML

The [CTD 2023 GNN2 config](https://github.com/GNN4ITkTeam/CommonFramework/blob/6accee19051789f7e426ced1226c3518738a80ce/examples/CTD_2023/gnn_train.yaml#L38)
uses 12 node features and six edge features for ATLAS ITk. ColliderML has
four of those node features, `r`, `phi`, `z`, and `eta`. When GNN2 loads a
ColliderML graph, ACORN can compute all six edge features from those hit
coordinates. The other eight node features describe ITk clusters and have
no direct equivalent in ColliderML.

## From raw files to a training batch

```mermaid
flowchart TD
    A["ColliderML Parquet<br/>Measured hits and simulated particle truth"]
    B["ACORN reader saves an event .pyg<br/>Hit coordinates and true connections"]
    C["Trained metric learner proposes candidate edges<br/>Saves a new .pyg with hit coordinates,<br/>candidate connections, and their truth labels"]
    D["ACORN loads the graph for GNN2<br/>Assigns loss weights, scales the hit coordinates,<br/>then computes the requested edge features"]
    E["GNN2 sees one event graph per batch<br/>Hit features, candidate connections, edge features"]
    F["Training loss compares predictions with truth<br/>and applies the loss weights"]

    A --> B --> C --> D --> E
    E -->|"One prediction per candidate edge"| F
    D -->|"Truth labels and weights"| F
```

## What metric learning saves

The [ColliderML reader config](../projects/CommonFramework/examples/Example_ColliderML/data_reader.yaml)
lists the hit and truth fields to write. At inference, the metric learner
uses the hit embeddings to find candidate edges. It adds `edge_index`,
`edge_y`, and `track_to_edge_map`, undoes its input scaling, and saves the
event with its hit fields. The embeddings and distances stay in memory.
Keep `variable_with_prefix: true` for the field names in this guide.
[Metric learning inference and save](../projects/CommonFramework/acorn/stages/graph_construction/models/metric_learning.py#L457)

To try another hit feature in GNN2, check whether the saved graph already
contains it. If it does, edit the GNN2 config and reuse the same graphs.

ACORN adds `hit_R` when it orders edges and the field is missing. It
calculates `hit_r**2 + hit_z**2` before undoing the metric learner's input
scales, so check those scales before using `hit_R` as a GNN2 input.
[Edge ordering](../projects/CommonFramework/acorn/stages/track_building/utils.py#L327)

## Node features

| CTD 2023 | ColliderML graph field | What it measures |
| --- | --- | --- |
| `r` | `hit_r` | Distance of the hit from the beam axis, in mm. |
| `phi` | `hit_phi` | Azimuth around the beam axis, in radians. |
| `z` | `hit_z` | Position along the beam axis, in mm. |
| `eta` | `hit_eta` | Pseudorapidity calculated from the measured hit position. |
| `cluster_r_1`, `cluster_phi_1`, `cluster_z_1`, `cluster_eta_1` | None | Coordinates of the first ITk cluster. |
| `cluster_r_2`, `cluster_phi_2`, `cluster_z_2`, `cluster_eta_2` | None | Coordinates of the second ITk cluster. |

The first four rows describe the same quantities. Their distributions can
differ with detector geometry. The [ColliderML config](../configs/colliderml_gnn2.yaml)
uses `hit_r`, `hit_phi`, and `hit_z`. It divides radius and z by 1000 and
phi by π, as CTD 2023 does. To add `hit_eta`, use a scale of 1.

### Other node inputs to try

- The reader saves Cartesian coordinates `hit_x`, `hit_y`, and `hit_z` in mm.
- ACORN can derive `hit_cosphi` and `hit_sinphi` from `hit_phi` when GNN2
  loads the graph. Using both in place of phi removes the jump at ±π. Give
  both a scale of 1.
  [Derived node features](../projects/CommonFramework/acorn/utils/loading_utils.py#L375)
- The reader saves `hit_detector`, `hit_volume_id`, `hit_layer_id`,
  `hit_surface_id`, and `hit_module_id`. Use these as categories if we test
  detector location as an input. Use `hit_id` to look up hits within an event.

The [ColliderML dataset schema](https://huggingface.co/datasets/CERN/ColliderML-Release-1#data-fields-by-object-type)
includes hit time. The example reader config omits it.

## Edge features

When GNN2 loads a graph, ACORN scales the node inputs, then computes any
missing features listed in `edge_features` from the two hits on each
candidate edge.
[Edge feature calculation](../projects/CommonFramework/acorn/utils/loading_utils.py#L417)

| CTD 2023 | ColliderML config key | Calculation | In our starting config |
| --- | --- | --- | --- |
| `dr` | `edge_dr` | Destination radius minus source radius. | Yes |
| `dphi` | `edge_dphi` | Wrapped azimuth difference divided by π. | Yes |
| `dz` | `edge_dz` | Destination z minus source z. | Yes |
| `deta` | `edge_deta` | Destination eta minus source eta. Needs `hit_eta`. | No |
| `phislope` | `edge_phislope` | `edge_dphi / edge_dr`, clipped to `[-100, 100]`. | No |
| `rphislope` | `edge_rphislope` | Mean endpoint radius times the clipped phi slope. | No |

`node_scales` applies only to fields in `node_features`. If you drop
`hit_r` from that list, ACORN uses the saved radius in mm for
`edge_dr` and the slope calculations.

## Truth fields and training weights

`edge_y` labels each candidate edge. `track_edges` lists the true
connections. `track_to_edge_map` gives the candidate index for each true
edge, with `-1` for a missed edge. The reader also saves `hit_true_x`,
`hit_true_y`, `hit_true_z`, and the configured `track_particle_*` fields.
Use simulation truth for labels, weights, and evaluation.

The ColliderML config gives full weight to true edges from primary
particles with at least three hits and `pT >= 1 GeV`. That threshold equals
the CTD cut of `pt >= 1000 MeV`. CTD also filtered by particle type,
production radius, and split clusters when assigning weights.

## Compare feature sets

Use the three node and three edge features in the ColliderML config as
the baseline. Keep the graphs and truth weights fixed. Try adding
`hit_eta` and `edge_deta` together, or test the two slope features. Train
a checkpoint for each input layout. Use the same feature order and scales
for training, quantization, and evaluation. The old ITk checkpoint expects
the original input widths.

## Inspect a saved graph

From the repo root, run this on a trusted event file to list its tensor
names, types, and shapes.

```sh
uv run python - /path/to/event.pyg.gz <<'PY'
import sys

import torch
from acorn.utils.loading_utils import load_pyg

event = load_pyg(sys.argv[1], map_location="cpu")
for name, value in sorted(event.to_dict().items()):
    if isinstance(value, torch.Tensor):
        print(f"{name:30} {str(value.dtype):16} {tuple(value.shape)}")
PY
```
