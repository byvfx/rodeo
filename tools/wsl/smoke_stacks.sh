#!/usr/bin/env bash
# Phase 1 smoke: stacks with both reference solvers (prints a few health lines each).
source /mnt/c/rbd-nedo/tools/wsl/env.sh
cd "$REPO"
run() { echo "== $*"; "$PY" experiments/phase1_smoke.py "$@" 2>&1 | grep -E '^scene|^step|^status|Error|Traceback|File "/mnt' | cut -c1-260; }
run --scene stack5 --solver newton --steps 240 --every 40
run --scene stack5 --solver block --steps 240 --every 40
run --scene stack20 --solver newton --steps 240 --every 40
run --scene stack20 --solver block --steps 240 --every 40
