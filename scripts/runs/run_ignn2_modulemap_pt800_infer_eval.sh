#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
J=$SCRIPTS
CKPT=$DATA_DIR/colliderml_modulemap_pt800/ignn2_pt800/frozen/ignn2_modulemap_pt800_epoch19.ckpt
bash $J/runs/run_acorn.sh infer src/configs/gnn_infer_ignn2_modulemap_pt800.yaml -c "$CKPT"
bash $J/runs/run_acorn.sh eval  src/configs/gnn_eval_ignn2_modulemap_pt800.yaml -c "$CKPT" -d testset
