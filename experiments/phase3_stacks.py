"""Phase 3: the Phase 2 gate scenes at contact stiffness 1e6, Phase 2 network against the retrained one.

    python experiments/phase3_stacks.py --no-video

The rollout loop, metrics and traces are those of the Phase 1 reference benchmark; only the config differs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1_reference import main  # noqa: E402

if __name__ == "__main__":
    main(default_config="configs/phase3_stacks.yaml")
