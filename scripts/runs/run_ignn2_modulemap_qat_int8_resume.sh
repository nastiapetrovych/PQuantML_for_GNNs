#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
J=$SCRIPTS
CKPT=$DATA_DIR/colliderml_modulemap_pt800/ignn2_pt800_qat_int8/artifacts/best-c6hq8jry-val_loss=0.006150-epoch=5.ckpt
CFG=${CFG:-src/configs/gnn_qat_int8_ignn2_modulemap_pt800_resume.yaml}
bash $J/runs/run_acorn.sh train "$CFG" -c "$CKPT" --load_only_model_parameters true
