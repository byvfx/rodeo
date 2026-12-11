#!/usr/bin/env bash
# One-time setup of the NeDO authors' rigid solver (newton-physics/newton-neural PR #8, draft) in its own
# environment, separate from ~/envs/nedo. Used only as a comparison point (experiments/phase1_nedo_rigid.py).
#   wsl -d Ubuntu -- bash /mnt/c/<checkout>/tools/wsl/setup_newton_neural.sh
set -euo pipefail
SRC="$HOME/src/newton-neural"
COMMIT=64911417bcb9b3fcd5105087c52ba47da4ac3733   # PR #8 head on 2026-12-08
BASE="$HOME/envs/newton-neural-base"              # python 3.12 + uv (the package supports 3.11/3.12 only)

mkdir -p "$HOME/src"
[ -d "$SRC" ] || git clone -q https://github.com/newton-physics/newton-neural "$SRC"
cd "$SRC"
git fetch -q origin pull/8/head
git checkout -q "$COMMIT"

[ -x "$BASE/bin/uv" ] || "$HOME/miniforge3/bin/conda" create -y -q -p "$BASE" -c conda-forge python=3.12 uv
# uv.lock pins newton, warp, torch and mujoco-warp to what the PR was developed against.
"$BASE/bin/uv" sync --frozen --python "$BASE/bin/python" --extra examples
"$BASE/bin/uv" pip install --python "$SRC/.venv/bin/python" pyyaml trimesh scipy imageio imageio-ffmpeg pyvista matplotlib
"$SRC/.venv/bin/python" - <<'EOF'
import newton, torch, warp, newton_neural
print("newton", newton.__version__, "| warp", warp.__version__, "| torch", torch.__version__,
      "| cuda", torch.cuda.is_available(), "| newton_neural", newton_neural.__version__)
EOF
