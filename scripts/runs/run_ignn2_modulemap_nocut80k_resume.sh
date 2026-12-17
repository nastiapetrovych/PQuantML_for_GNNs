#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
bash $SCRIPTS/runs/run_acorn.sh train src/configs/gnn_train_ignn2_modulemap_nocut_80k.yaml -c $DATA_DIR/colliderml_modulemap_nocut/ignn2_h128_fp32_80k/artifacts/last-gmmzhluf.ckpt
