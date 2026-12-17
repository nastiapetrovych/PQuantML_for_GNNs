#!/bin/bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
J=$SCRIPTS
mkdir -p $LOG_DIR/precut
echo "host: $(hostname) start: $(date)"
sed -n "$1,$2p" $J/runs/precut_modulemap.args | xargs -P 4 -L 1 bash -c \
  'bash '$J'/runs/run_precut_modulemap.sh "$0" "$1" > '$LOG_DIR'/precut/precut.$0.$1.out 2>&1 && echo "ok $0 $1" || echo "FAILED $0 $1"'
echo "done: $(date)"
