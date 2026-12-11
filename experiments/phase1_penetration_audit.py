"""Re-measure Phase 0 rollouts with real penetration depth (winding number) instead of tri-tri pair counts.

Writes `penetration_mm_max` / `penetration_mm_final` into each case's metrics.json and prints a
comparison table: tri-tri pairs vs. actual overlap depth.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rbdnedo import metrics as M  # noqa: E402

root = Path(sys.argv[1])
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 10
rows = []
for mfile in sorted(root.glob("*/metrics.json")):
    m = json.loads(mfile.read_text())
    if m.get("failure_mode") == "timeout" or not (mfile.parent / "rollout.npz").exists():
        continue
    d = np.load(mfile.parent / "rollout.npz")
    pos = d["positions"]
    finite = np.isfinite(pos).all(axis=(1, 2))
    pos = pos[: int(np.argmin(finite)) if not finite.all() else len(pos)]
    vb = d["component_id"].astype(int)
    faces = d["faces"]
    fb = d["face_component_id"] if "face_component_id" in d else vb[faces[:, 0]]
    frames = list(range(0, len(pos), stride)) + [len(pos) - 1]
    depth = np.array([M.penetration_depths(pos[f], faces, fb, vb).max() for f in frames]) * 1000
    m["penetration_mm_max"] = float(depth.max())
    m["penetration_mm_final"] = float(depth[-1])
    mfile.write_text(json.dumps(m, indent=2, default=float))
    rows.append((mfile.parent.name, m.get("intersections_max"), m["penetration_mm_max"], m["penetration_mm_final"],
                 m.get("failure_mode")))
    print(f"{mfile.parent.name:32s} pairs_max={m.get('intersections_max', '-'):>5}  "
          f"pen_max={m['penetration_mm_max']:8.3f}mm  pen_final={m['penetration_mm_final']:8.3f}mm  "
          f"{m.get('failure_mode')}", flush=True)
