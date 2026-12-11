#!/usr/bin/env bash
# Run a repo script inside the NeDO env: tools/wsl/py.sh experiments/foo.py --args
source /mnt/c/rbd-nedo/tools/wsl/env.sh
cd "$REPO"
exec "$PY" "$@"
