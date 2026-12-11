#!/usr/bin/env bash
# Phase 0.3 follow-ups: pile on a big ground, yaw-jittered stacks, and two settings variants.
P=/mnt/c/rbd-nedo/tools/wsl/phase0_probe.sh
R=/mnt/c/rbd-nedo/results/2026-12-10_phase0_tet_probe
bash $P sweep --root $R --only pile50
bash $P sweep --root $R --only stack5y stack20y --youngs 1e7 1e8 --iters-list 10 30
for v in qr20 k1e4; do
  bash $P sweep --root $R --variant $v --only cube stack5 stack20 --youngs 1e7 1e8 --iters-list 10 30
done
bash $P reanalyze --root $R
