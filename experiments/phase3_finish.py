"""Phase 3, the pieces left at the boundary report: glue that breaks on accumulated impact (half-life,
propagation) and animated bodies that push and are released. Scenes and settings: configs/phase3_finish.yaml.

    python experiments/phase3_finish.py [--scenes a,b] [--solvers x] [--no-video] [--steps N]
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase3_glue  # noqa: E402

if __name__ == "__main__":
    phase3_glue.main(["--config", str(REPO / "configs/phase3_finish.yaml"), *sys.argv[1:]])
