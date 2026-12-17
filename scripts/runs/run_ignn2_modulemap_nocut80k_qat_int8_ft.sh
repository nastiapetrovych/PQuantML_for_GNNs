#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D=$DATA_DIR/colliderml_modulemap_nocut/ignn2_h128_fp32_80k/artifacts
FP32=${FP32:-$(ls -t $D/best-*.ckpt | head -1)}
CFG=src/configs/gnn_qat_int8_ignn2_modulemap_nocut_80k_ft10k.yaml
echo "FP32 init: $FP32"
if [ -n "$CKPT" ]; then bash $SCRIPTS/runs/run_acorn.sh train "$CFG" -c "$CKPT"; else bash $SCRIPTS/runs/run_acorn.sh train "$CFG" -c "$FP32" --load_only_model_parameters true; fi
