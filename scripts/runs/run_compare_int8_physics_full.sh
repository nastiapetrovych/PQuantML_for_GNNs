#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
ENV=$PYENV
export PATH=${ENV:+$ENV/bin:}$PATH KERAS_BACKEND=torch WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$REPO"
FP32=$1; QAT=$2; OUT=$3; CFG=$4; ECFG=$5; shift 5
echo "host: $(hostname)  start: $(date)"; nvidia-smi -L 2>/dev/null || true
python $SCRIPTS/compare_int8_physics_full.py --config "$CFG" --eval-config "$ECFG" \
  --fp32-ckpt "$FP32" --qat-ckpt "$QAT" --out "$OUT" "$@"
echo "done: $(date)"
