#!/usr/bin/env bash
# Phase 1 benchmark: all scenes x solvers (or pass experiment args through).
source /mnt/c/rbd-nedo/tools/wsl/env.sh
cd "$REPO"
"$PY" experiments/phase1_reference.py "$@" 2>&1 | grep -vE '^Module|^Warp |CUDA Toolkit|Devices:|"cpu"|"cuda:0"|Kernel cache|\.cache/warp|^\s*$'
