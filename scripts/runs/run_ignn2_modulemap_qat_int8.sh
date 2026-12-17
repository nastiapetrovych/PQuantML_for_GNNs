#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
J=$SCRIPTS
CKPT=$DATA_DIR/colliderml_modulemap_pt800/ignn2_pt800/frozen/ignn2_modulemap_pt800_epoch19.ckpt
CFG=${CFG:-src/configs/gnn_qat_int8_ignn2_modulemap_pt800.yaml}
bash $J/runs/run_acorn.sh train "$CFG" -c "$CKPT" --load_only_model_parameters true
