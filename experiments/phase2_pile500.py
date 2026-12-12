"""Phase 2 gate scene: Newton, block descent and the trained body network on a 500-piece rubble pile.

    python experiments/phase2_pile500.py                     # 2 s rollouts, traces, table
    python experiments/phase2_pile500.py --steps 10 --no-video --out results/_probe   # cost and memory first

The rollout loop, metrics and traces are those of the Phase 1 reference benchmark; only the config differs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1_reference import main  # noqa: E402

if __name__ == "__main__":
    main(default_config="configs/phase2_pile500.yaml")
