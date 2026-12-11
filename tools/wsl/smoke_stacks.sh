#!/usr/bin/env bash
# Phase 1 smoke: each scene with the given solvers (prints a few health lines each).
#   smoke_stacks.sh "stack20 pile50 wall" "newton block" [steps]
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
cd "$REPO"
SCENES=${1:-"stack5 stack20"}; SOLVERS=${2:-"newton block"}; STEPS=${3:-240}
for scene in $SCENES; do for solver in $SOLVERS; do
  echo "== $scene $solver"
  "$PY" experiments/phase1_smoke.py --scene "$scene" --solver "$solver" --steps "$STEPS" --every $((STEPS / 6)) 2>&1 \
    | grep -E '^scene|^step|^status|Error|Traceback|File "/mnt' | cut -c1-250
done; done
