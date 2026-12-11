"""Print a body's centroid trajectory + rigidity over time for one probe case (debug aid)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rbdnedo import metrics as M  # noqa: E402

case = Path(sys.argv[1])
body = int(sys.argv[2]) if len(sys.argv) > 2 else -1
every = int(sys.argv[3]) if len(sys.argv) > 3 else 6
d = np.load(case / "rollout.npz")
pos = d["positions"].astype(np.float64)
vb = d["component_id"].astype(int)
body = vb.max() if body < 0 else body
fdt = float(d["dt"])
c = M.body_centroids(pos, vb)[:, body]
rig = M.rigidity_drift(pos[0], pos, vb)
ids = vb == body
for f in range(0, len(pos), every):
    v = np.linalg.norm(c[min(f + 1, len(c) - 1)] - c[f]) / fdt
    print(f"t={f * fdt:5.2f}s  c=({c[f, 0]:+.4f},{c[f, 1]:+.4f},{c[f, 2]:+.4f})  speed={v:6.3f}  "
          f"miny={pos[f, ids, 1].min() * 1000:+7.2f}mm  orth={rig['orth_per_body'][f, body]:.4f}")
