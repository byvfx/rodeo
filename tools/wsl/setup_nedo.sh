#!/usr/bin/env bash
# One-time setup of the main environment (~/envs/nedo) from the exact package lists of another machine.
#   wsl -d Ubuntu -- bash /mnt/c/<checkout>/tools/wsl/setup_nedo.sh [folder with nedo.conda-explicit.txt and nedo.pip-freeze.txt]
# Also installs Miniforge in ~/miniforge3, which setup_newton_neural.sh needs. Safe to run again.
set -euo pipefail
LISTS="$(cd "${1:-/mnt/c/rodeo_transfer/wsl-package-lists}" && pwd)"
ENV="$HOME/envs/nedo"
CONDA="$HOME/miniforge3/bin/conda"
for f in nedo.conda-explicit.txt nedo.pip-freeze.txt; do
  [ -f "$LISTS/$f" ] || { echo "missing $LISTS/$f" >&2; exit 1; }
done

if [ ! -x "$CONDA" ]; then
  installer="$(mktemp --suffix=.sh)"
  trap 'rm -f "$installer"' EXIT
  curl -fsSL -o "$installer" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$installer" -b -p "$HOME/miniforge3"
fi

[ -x "$ENV/bin/python" ] || "$CONDA" create -y -q -p "$ENV" --file "$LISTS/nedo.conda-explicit.txt"
# --no-deps: the list is complete, so nothing may be added or moved to another version.
"$ENV/bin/python" -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu126 \
  -r "$LISTS/nedo.pip-freeze.txt"
"$ENV/bin/python" - <<'EOF'
import torch, warp
print("torch", torch.__version__, "| warp", warp.__version__)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside WSL")
print("cuda", torch.cuda.get_device_name(0))
EOF
