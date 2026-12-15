"""Phase 3: the six-axis joint and its presets with the reference solver (config: configs/phase3_joints6.yaml).

    python experiments/phase3_joints6.py [--scenes a,b] [--solvers x,y] [--no-video] [--steps N]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase3_glue  # noqa: E402

if __name__ == "__main__":
    config = Path(__file__).resolve().parents[1] / "configs/phase3_joints6.yaml"
    phase3_glue.main(["--config", str(config), *sys.argv[1:]])
