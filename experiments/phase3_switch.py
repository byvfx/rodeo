"""Phase 3: breaking and switching of constraints (config: configs/phase3_switch.yaml).

    python experiments/phase3_switch.py [--scenes a,b] [--solvers x,y] [--no-video] [--steps N]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase3_glue  # noqa: E402

if __name__ == "__main__":
    config = Path(__file__).resolve().parents[1] / "configs/phase3_switch.yaml"
    phase3_glue.main(["--config", str(config), *sys.argv[1:]])
