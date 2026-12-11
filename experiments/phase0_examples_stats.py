"""Phase 0.1: summarize NeDO example runs (ms/step, effective FPS) from results/<date>_phase0_examples/."""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
root = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "2026-12-10_phase0_examples"
base = yaml.safe_load((REPO / "third_party/nedo/config.yaml").read_text())
rows = []
for case in ["squishy-ball", "beam-stiffness-ratio", "sphere"]:
    d = np.load(root / case / "rollout.npz")
    m = [json.loads(line) for line in (root / case / "metrics.jsonl").read_text().splitlines() if line.strip()]
    plan = yaml.safe_load((root / case / "plan.yaml").read_text())
    dt = (plan.get("physics") or {}).get("dt", base["physics"]["dt"])
    iters = (plan.get("solver") or {}).get("iterations", base["solver"]["iterations"])
    ms = 1000 * (m[-1]["seconds"] - m[0]["seconds"]) / (m[-1]["step"] - m[0]["step"])
    rows.append({"case": case, "verts": int(d["positions"].shape[1]), "surface_tris": int(len(d["faces"])),
                 "dt": dt, "iterations": iters, "steps": m[-1]["step"], "ms_per_step": round(ms, 2),
                 "effective_fps_60hz": round(60 * dt / (ms / 1000), 1)})
    print(rows[-1])
(root / "summary.json").write_text(json.dumps(rows, indent=1))
