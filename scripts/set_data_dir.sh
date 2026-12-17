#!/bin/bash
set -e
[ -z "$1" ] && { sed -n '2,6p' "$0"; exit 1; }
CONFIGS=$(cd "$(dirname "${BASH_SOURCE[0]}")/../src/configs" && pwd)
sed -i "s#/eos/home-a/apetrovy/PQuant/datasets#${1%/}#g" "$CONFIGS"/*.yaml
[ -n "$2" ] && sed -i "s#/eos/project/n/ngt2-4/gnn_colliderml/full_odd_new_cuts#${2%/}#g" "$CONFIGS"/*.yaml
echo "updated $(ls "$CONFIGS"/*.yaml | wc -l) configs in $CONFIGS"
