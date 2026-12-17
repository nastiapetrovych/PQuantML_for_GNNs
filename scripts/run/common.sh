# Sourced by scripts/run/*.sh. Needs env.sh (see env.example.sh) and rendered configs (scripts/render_configs.py).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -f "$ROOT/env.sh" ] && source "$ROOT/env.sh"
: "${RUN_DIR:?set RUN_DIR (source env.sh)}"
export KERAS_BACKEND=${KERAS_BACKEND:-torch} WANDB_MODE=${WANDB_MODE:-offline} PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
CFG=$ROOT/configs/local
ACORN_DIR=${ACORN_DIR:-$ROOT/projects/CommonFramework}
[ -d "$CFG" ] || { echo "no rendered configs: run  python scripts/render_configs.py"; exit 1; }

acorn_run() {  # acorn <train|infer|eval> <config> [args]; run from the ACORN checkout like the original jobs
  (cd "$ACORN_DIR" && acorn "$@")
}

best_ckpt() {  # newest best-*.ckpt of a stage dir
  ls -t "$1"/artifacts/best-*.ckpt 2>/dev/null | head -1
}

pick_ckpt() {  # pick_ckpt <stage_dir> <file in CKPT_DIR>: own run first, else the downloaded checkpoint
  local c
  c=$(best_ckpt "$1")
  if [ -z "$c" ] && [ -n "${CKPT_DIR:-}" ] && [ -f "$CKPT_DIR/$2" ]; then c=$CKPT_DIR/$2; fi
  [ -n "$c" ] || { echo "no checkpoint in $1/artifacts and no $2 in CKPT_DIR" >&2; exit 1; }
  echo "$c"
}
