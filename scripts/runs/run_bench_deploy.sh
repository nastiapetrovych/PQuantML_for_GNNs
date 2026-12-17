#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
FP32=$1; QAT=$2; OUT=$3; shift 3
ENV=$PYENV
TRT=$TRT_DIR
export PATH=${ENV:+$ENV/bin:}$PATH KERAS_BACKEND=torch WANDB_MODE=offline PYTHONUNBUFFERED=1
[ -n "$TRT" ] && export PYTHONPATH=$TRT${PYTHONPATH:+:$PYTHONPATH} LD_LIBRARY_PATH=$TRT/tensorrt_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$REPO"
CFG=src/configs/gnn_qat_int8_ignn2_pt800.yaml
echo "host: $(hostname)  start: $(date)"; nvidia-smi -L 2>/dev/null || true; nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || true
python -c "import tensorrt; print('tensorrt', tensorrt.__version__)"
python $SCRIPTS/bench_deploy.py --config "$CFG" --fp32-ckpt "$FP32" --qat-ckpt "$QAT" --out "$OUT" "$@"
echo "done: $(date)"
