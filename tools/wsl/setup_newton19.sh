#!/usr/bin/env bash
# One-time setup of Newton 1.9 in its own environment, for rerunning the Phase 1 AVBD baseline (SolverVBD) on it
# (configs/phase1_avbd_newton19.yaml). Separate from ~/envs/nedo and from the newton-neural env (Newton 1.8).
#   wsl -d Ubuntu -- bash /mnt/c/<checkout>/tools/wsl/setup_newton19.sh
set -euo pipefail
ENV="$HOME/envs/newton19"
[ -x "$ENV/bin/uv" ] || "$HOME/miniforge3/bin/conda" create -y -q -p "$ENV" -c conda-forge python=3.12 uv
"$ENV/bin/uv" pip install --python "$ENV/bin/python" "newton==1.9.0" pyyaml trimesh scipy imageio imageio-ffmpeg \
    pyvista matplotlib
"$ENV/bin/python" - <<'PY'
import newton, warp
print("newton", newton.__version__, "| warp", warp.__version__)
PY
