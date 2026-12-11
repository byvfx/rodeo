"""Does Warp's intersect_tri_tri report false positives for separated, nearly coplanar faces (float32)?

Two Kuhn-split 0.1 m cubes (surface only, like the stack probe), stacked with a vertical gap g,
optionally with a small yaw. Counts 'intersecting' pairs with our IntersectionCounter vs. the
true answer (0 for g > 0), and reports the winding-number penetration depth.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rbdnedo import metrics as M  # noqa: E402
from rbdnedo.scenes.tetmesh import cuboid_tets  # noqa: E402


def surface(v, t):
    f = t[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    key = np.sort(f, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return f[cnt[inv.ravel()] == 1]


v, t = cuboid_tets(3, 0.1)
f = surface(v, t)
for yaw in (0.0, 2.0):
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    for gap in (1e-3, 1e-4, 1e-5, 1e-6, 0.0, -1e-4, -1e-3):
        upper = v @ rot.T + [0, 0.1 + gap, 0]
        pts = np.vstack([v, upper])
        faces = np.vstack([f, f + len(v)])
        fb = np.r_[np.zeros(len(f), int), np.ones(len(f), int)]
        vb = np.r_[np.zeros(len(v), int), np.ones(len(v), int)]
        n = M.IntersectionCounter(faces, fb)(pts)
        d = M.penetration_depths(pts, faces, fb, vb).max()
        print(f"yaw={yaw:3.1f}deg gap={gap:+.0e} m: tri-tri pairs={n:4d}  max depth={d * 1000:.4f} mm")
