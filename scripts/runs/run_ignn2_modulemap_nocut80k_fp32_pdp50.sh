#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
CFG=src/configs/gnn_train_ignn2_modulemap_nocut_80k_fp32_pdp50.yaml
bash $SCRIPTS/runs/run_acorn.sh train "$CFG" ${CKPT:+-c "$CKPT"}
