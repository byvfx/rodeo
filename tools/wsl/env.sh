# Source me inside WSL: puts the NeDO conda env (python + gcc for Triton) first on PATH.
export NEDO_ENV="$HOME/envs/nedo"
export PATH="$NEDO_ENV/bin:$PATH"
export CC="$NEDO_ENV/bin/gcc"
export CXX="$NEDO_ENV/bin/g++"
export PY="$NEDO_ENV/bin/python"
export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
