"""Seeded Voronoi fracture of a box into convex chunks (closed, outward-wound triangle meshes)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection


def _outward_hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hull = ConvexHull(points)
    verts = points[hull.vertices]
    remap = -np.ones(len(points), np.int64)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    faces = remap[hull.simplices]
    centroid = verts.mean(0)
    tri = verts[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = ((tri[:, 0] - centroid) * normal).sum(1) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return verts, faces


def voronoi_box(n: int, extents, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split an axis-aligned box centred at the origin into `n` convex Voronoi cells."""
    rng = np.random.default_rng(seed)
    half = np.asarray(extents, np.float64) / 2
    seeds = rng.uniform(-half * 0.95, half * 0.95, size=(n, 3))
    box = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            a = np.zeros(3)
            a[axis] = sign
            box.append(np.r_[a, -half[axis]])  # a.x - half <= 0
    box = np.array(box)
    chunks = []
    for i, s in enumerate(seeds):
        others = np.delete(seeds, i, axis=0)
        normal = others - s  # points with (x - mid).normal <= 0 are on s's side
        mid = (others + s) / 2
        bis = np.c_[normal, -(normal * mid).sum(1)]
        hs = HalfspaceIntersection(np.vstack([box, bis]), s)
        verts, faces = _outward_hull(hs.intersections)
        chunks.append((verts, faces))
    return chunks
