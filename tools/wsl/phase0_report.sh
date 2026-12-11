#!/usr/bin/env bash
# Rebuild Phase 0.3 summaries and tables from the per-case metrics.json files.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/env.sh"
cd "$REPO"
R=results/2026-12-10_phase0_tet_probe
"$PY" experiments/phase0_tet_probe.py summarize --root "$R" > /dev/null
"$PY" experiments/phase0_counts.py "$R" | tee "$R/counts.md"
"$PY" experiments/phase0_table.py "$R" > "$R/table_base.md"
"$PY" experiments/phase0_table.py "$R" qr20 > "$R/table_qr20.md"
"$PY" experiments/phase0_table.py "$R" k1e4 > "$R/table_k1e4.md"
cp "$R/table_base.md" "$R/summary.md"
