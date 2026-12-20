"""Phase 4: the glued wall in RODEO and in Houdini's Bullet solver (configs/phase4_bullet_ab.yaml).

    python experiments/phase4_bullet_ab.py [--config ...] [--out results/<date>_phase4_bullet_ab]

The RODEO half: one run of `tools/houdini/solve_scene.py` per glue strength, into `rodeo/<strength>.npz` (+ `.json`
with its metrics). A run whose metrics exist is not repeated. (The Bullet half needs Houdini; not written yet.)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase4_bullet_ab.yaml"))
    ap.add_argument("--out", default=str(REPO / f"results/{date.today()}_phase4_bullet_ab"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    failed = 0
    for strength in cfg["rodeo"]["strength_per_area"]:
        out = Path(args.out).resolve() / "rodeo" / f"{strength:g}.npz"
        report = Path(f"{out}.json")
        if not report.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(REPO / "tools/houdini/solve_scene.py"), str(REPO / cfg["scene"]), str(out),
                            "--config", str(REPO / cfg["rodeo"]["config"]), "--frames", str(cfg["frames"]),
                            "--set", f"glue.strength_per_area={strength}"], cwd=REPO)
        if not report.exists():
            print(f"{strength:g} Pa: failed", flush=True)
            failed += 1
            continue
        m = json.loads(report.read_text())
        print(f"{strength:g} Pa: {m['status']}, broken {m['broken']} of {m['constraints']}, "
              f"{m['ms_per_step_mean']:.0f} ms/step, penetration {m['penetration_mm_max']:.3f} mm", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
