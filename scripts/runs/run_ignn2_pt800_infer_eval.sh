#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
J=$SCRIPTS
CKPT=$DATA_DIR/colliderml_ttbar_pu200/ignn2_pt800/frozen/ignn2_pt800_epoch70.ckpt
bash $J/runs/run_acorn.sh infer src/configs/gnn_infer_ignn2_pt800.yaml -c "$CKPT"
bash $J/runs/run_acorn.sh eval  src/configs/gnn_eval_ignn2_pt800.yaml -c "$CKPT" -d valset
bash $J/runs/run_acorn.sh eval  src/configs/gnn_eval_ignn2_pt800.yaml -c "$CKPT" -d testset
