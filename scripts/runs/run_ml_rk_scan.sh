#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
ENV=$PYENV
export PATH=${ENV:+$ENV/bin:}$PATH KERAS_BACKEND=torch WANDB_MODE=offline
cd "$REPO"
echo "host: $(hostname)  start: $(date)"; nvidia-smi -L 2>/dev/null || true
python $SCRIPTS/scan_ml_rk.py "$@"
echo "done: $(date)"
