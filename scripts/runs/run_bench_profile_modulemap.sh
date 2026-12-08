#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
J=$SCRIPTS
D=$DATA_DIR/colliderml_modulemap_pt800
CFG=src/configs/gnn_qat_int8_ignn2_modulemap_pt800.yaml
FP32=$D/ignn2_pt800/frozen/ignn2_modulemap_pt800_epoch19.ckpt
QAT="$D/ignn2_pt800_qat_int8/artifacts/best-c6hq8jry-val_loss=0.006150-epoch=5.ckpt"
OUT=$D/ignn2_pt800_deploy_bench
bash $J/runs/run_bench_deploy.sh "$FP32" "$QAT" "$OUT" --config "$CFG" --n-events 200 --n-timing 50 "$@"
bash $J/runs/run_profile_trt.sh "$FP32" "$OUT" --config "$CFG"
