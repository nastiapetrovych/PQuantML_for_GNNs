#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
J=$SCRIPTS
CKPT=$DATA_DIR/colliderml_modulemap_pt800/ignn2_pt800_qat_int8_v2/artifacts/best-i3tmpt0x-val_loss=0.004182-epoch=2.ckpt
CFG=${CFG:-src/configs/gnn_qat_int8_pdp50_ignn2_modulemap_pt800.yaml}
bash $J/runs/run_acorn.sh train "$CFG" -c "$CKPT" --load_only_model_parameters true
