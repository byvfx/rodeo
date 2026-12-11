"""Sanity checks on probe rollouts: where do bodies fall below ground; when do intersections start."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rbdnedo import metrics as M  # noqa: E402

for case in map(Path, sys.argv[1:]):
    d = np.load(case / "rollout.npz")
    pos = d["positions"].astype(np.float64)
    vb = d["component_id"].astype(int)
    faces = d["faces"]
    fb = d["face_component_id"] if "face_component_id" in d else vb[faces[:, 0]]
    fdt = float(d["dt"])
    c = M.body_centroids(pos, vb)
    below = c[-1, :, 1] < -0.05
    print(f"== {case.name}: {below.sum()} of {c.shape[1]} bodies end below ground")
    for b in np.flatnonzero(below)[:5]:
        # first frame the body is below y=-5cm, and its horizontal position then
        f = int(np.argmax(c[:, b, 1] < -0.05))
        xz = c[max(f - 1, 0), b, [0, 2]]
        print(f"   body {b}: drops below at t={f * fdt:.2f}s, |x|,|z| there = {abs(xz[0]):.2f},{abs(xz[1]):.2f} "
              f"(ground half-width 1.5) -> {'OFF EDGE' if max(abs(xz)) > 1.5 else 'THROUGH GROUND'}")
    counter = M.IntersectionCounter(faces, fb)
    series = np.array([counter(p) for p in pos])
    first = int(np.argmax(series > 0)) if series.any() else -1
    print(f"   intersections: frame0={series[0]}, first>0 at t={first * fdt:.2f}s, "
          f"max={series.max()}, final={series[-1]}")
    # deepest inter-body overlap proxy: per adjacent stack pair, gap between top of lower and bottom of upper
    if case.name.startswith("stack"):
        n = vb.max() + 1
        gaps = [pos[-1, vb == i + 1, 1].min() - pos[-1, vb == i, 1].max() for i in range(n - 1)]
        print(f"   final vertical gaps between neighbours (mm): min={1000 * min(gaps):.1f}, "
              f"max={1000 * max(gaps):.1f}  (negative = overlap, ignoring tilt)")
