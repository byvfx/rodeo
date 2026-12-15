"""Phase 3: cone twist and slider joints with the reference solver (config: configs/phase3_joints.yaml).

    python experiments/phase3_joints.py [--scenes a,b] [--solvers x,y] [--no-video] [--steps N]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase3_glue  # noqa: E402

if __name__ == "__main__":
    config = Path(__file__).resolve().parents[1] / "configs/phase3_joints.yaml"
    phase3_glue.main(["--config", str(config), *sys.argv[1:]])
