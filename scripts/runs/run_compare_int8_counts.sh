#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
ENV=$PYENV
export PATH=${ENV:+$ENV/bin:}$PATH KERAS_BACKEND=torch WANDB_MODE=offline PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$REPO"
CFG=${CFG:-src/configs/gnn_qat_int8_ignn2_pt800.yaml}
echo "host: $(hostname)  start: $(date)"; nvidia-smi -L 2>/dev/null || true
python $SCRIPTS/compare_int8_counts.py --config "$CFG" --fp32-ckpt "$1" --qat-ckpt "$2" --out "$3"
echo "done: $(date)"
