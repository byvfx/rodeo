#!/usr/bin/env bash
# Phase 1.0: bisect where inter-body penetration enters the tet probe (results appended to one jsonl).
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
cd "$REPO"
OUT=results/2026-12-11_phase1_dat_leak/runs.jsonl
mkdir -p "$(dirname $OUT)"
run() { "$PY" experiments/phase1_dat_leak.py --out "$OUT" "$@" 2>&1 | grep -E '^\{"scene"' | cut -c1-400; }
run --scene stack5 --young 1e7 --iters 20 --steps 900 --set cuda_graph=false
run --scene stack5 --young 1e7 --iters 20 --steps 900 --set cuda_graph=false reuse_contacts=false
run --scene stack5 --young 1e7 --iters 20 --steps 900 --set cuda_graph=false rest_exclusion_radius=0.0
run --scene stack5 --young 1e7 --iters 20 --steps 900 --set cuda_graph=false --physics cloth_contact_stiffness=0.0
run --scene stack5 --young 1e7 --iters 20 --steps 900 --set cuda_graph=false dat=false
run --scene stack20 --young 1e7 --iters 10 --steps 900 --set cuda_graph=false
