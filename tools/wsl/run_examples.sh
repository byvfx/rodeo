#!/usr/bin/env bash
# Phase 0.1: run NeDO's own examples with the pretrained checkpoint and render them.
set -u
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
CKPT=${CKPT:-checkpoints/2026-12-05.pt}
OUT=$REPO/results/2026-12-10_phase0_examples
mkdir -p "$OUT"
cd $REPO/third_party/nedo
for c in "$@"; do
  rm -rf "$OUT/$c"
  start=$(date +%s.%N)
  $PY infer.py --config examples/configs/$c.yaml --weights $CKPT --output "$OUT/$c" > "$OUT/$c.log" 2>&1
  echo "$c infer exit=$? wall=$(echo "$(date +%s.%N) - $start" | bc)s"
  $PY render.py "$OUT/$c" >> "$OUT/$c.log" 2>&1
  echo "$c render exit=$?"
done
