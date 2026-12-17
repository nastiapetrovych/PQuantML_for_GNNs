#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
set -e
export PATH=${PYENV:+$PYENV/bin:}$PATH KERAS_BACKEND=torch OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "host: $(hostname) start: $(date)"
python $SCRIPTS/precut_modulemap.py --split "$1" --chunk "$2" --chunk-size 1000
echo "done: $(date)"
