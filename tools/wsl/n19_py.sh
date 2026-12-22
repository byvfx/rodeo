#!/usr/bin/env bash
# Run a repo script inside the Newton 1.9 env (see setup_newton19.sh): tools/wsl/n19_py.sh experiments/foo.py
REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)"
cd "$REPO"
exec "$HOME/envs/newton19/bin/python" "$@"
