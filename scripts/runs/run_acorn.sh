#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
ENV=$PYENV
export PATH=${ENV:+$ENV/bin:}$PATH
export KERAS_BACKEND=torch
export WANDB_MODE=offline
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$REPO"
echo "host: $(hostname)  start: $(date)"; nvidia-smi -L 2>/dev/null || true
acorn "$@"
echo "done: $(date)"
