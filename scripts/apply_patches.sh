#!/bin/bash
# Apply submodule fixes that are not upstream yet. Run after `git submodule update --init`.
set -e
cd "$(dirname "$0")/.."
apply() {
  if git -C "$1" apply -R --check "$PWD/$2" 2>/dev/null; then
    echo "already applied: $2"
  else
    git -C "$1" apply "$PWD/$2"
    echo "applied: $2"
  fi
}
apply projects/PQuantML patches/pquantml-layernorm-no-affine.patch
apply projects/CommonFramework patches/commonframework-quantize-layernorm.patch
