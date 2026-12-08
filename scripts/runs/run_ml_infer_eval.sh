#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
J=$SCRIPTS
CKPT=$DATA_DIR/colliderml_ttbar_pu200/metric_learning/artifacts/best-he5vf8pb-f1=0.001615-epoch=111.ckpt
bash $J/runs/run_acorn.sh infer src/configs/metric_learning_infer.yaml -c "$CKPT"
bash $J/runs/run_acorn.sh eval  src/configs/metric_learning_eval.yaml
