#!/usr/bin/env bash
# Render probe cases to mp4 with NeDO's render.py (uses each case's plan.yaml render block).
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
R=$REPO/results/2026-12-10_phase0_tet_probe
cd "$REPO/third_party/nedo"
for c in "$@"; do "$PY" render.py "$R/$c" 2>&1 | tail -1; done
