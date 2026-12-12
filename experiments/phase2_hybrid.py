"""Phase 2 fallback: network iterations followed by block-descent iterations, against block descent alone.

    python experiments/phase2_hybrid.py --no-video

The rollout loop, metrics and traces are those of the Phase 1 reference benchmark; only the config differs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1_reference import main  # noqa: E402

if __name__ == "__main__":
    main(default_config="configs/phase2_hybrid.yaml")
