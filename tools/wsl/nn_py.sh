#!/usr/bin/env bash
# Run a repo script inside the newton-neural env (see setup_newton_neural.sh): tools/wsl/nn_py.sh experiments/foo.py
REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd)"
# torch.compile needs a C compiler; reuse the NeDO env's gcc when the system has none.
if ! command -v cc >/dev/null 2>&1 && [ -x "$HOME/envs/nedo/bin/gcc" ]; then
  export CC="$HOME/envs/nedo/bin/gcc" CXX="$HOME/envs/nedo/bin/g++" PATH="$HOME/envs/nedo/bin:$PATH"
fi
cd "$REPO"
exec "$HOME/src/newton-neural/.venv/bin/python" "$@"
