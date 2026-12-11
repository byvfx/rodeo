#!/usr/bin/env bash
# Phase 0.3 probe driver: forwards args to experiments/phase0_tet_probe.py inside the NeDO env.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
cd "$REPO"
exec "$PY" experiments/phase0_tet_probe.py "$@"
