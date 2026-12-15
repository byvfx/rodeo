"""Seeded Voronoi fracture of a box into convex chunks (closed, outward-wound triangle meshes)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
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


def _inside_point(halfspaces: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """A point strictly inside {x : A x + b <= 0} (rows [A, b]) for Qhull: `guess` when it clearly is,
    else the centre of the largest ball inside (Chebyshev centre). The cell is the same either way."""
    a, b = halfspaces[:, :3], halfspaces[:, 3]
    norm = np.linalg.norm(a, axis=1)
    if float(((a @ guess + b) / norm).max()) < -1e-6:   # 1 µm clear of every face
        return guess
    res = linprog(np.r_[0.0, 0.0, 0.0, -1.0], A_ub=np.c_[a, norm], b_ub=-b,
                  bounds=[(None, None)] * 3 + [(0.0, None)], method="highs")
    if not res.success or res.x[3] <= 1e-12:
        raise ValueError("Voronoi cell vanishes: its seed lies within the gap of its neighbours")
    return res.x[:3]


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


def _polygon_area(points: np.ndarray, normal: np.ndarray) -> float:
    """Area of a planar convex polygon given as unordered vertices."""
    c = points.mean(0)
    u = np.linalg.svd(points - c)[2][0]
    v = np.cross(normal, u)
    rel = points - c
    order = np.argsort(np.arctan2(rel @ v, rel @ u))
    p = rel[order]
    return 0.5 * abs(float(np.cross(p, np.roll(p, -1, 0)).sum(0) @ normal))


def voronoi_fracture(n: int, extents, seed: int, gap: float = 0.005):
    """Voronoi cells of a box (same seeds as `voronoi_box`), each pulled back gap/2 from its neighbours.

    Returns (chunks, bonds): bonds is a list of (i, j, anchor (3,), area) for cells i < j that face each
    other across a gap; the anchor is the centre of the gap and the area that of the facing polygons.
    Contact needs the gap: touching pieces would start inside each other's contact radius.
    """
    rng = np.random.default_rng(seed)
    half = np.asarray(extents, np.float64) / 2
    seeds = rng.uniform(-half * 0.95, half * 0.95, size=(n, 3))
    box = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            a = np.zeros(3)
            a[axis] = sign
            box.append(np.r_[a, -half[axis]])
    box = np.array(box)
    chunks, faces_of = [], {}
    for i, s in enumerate(seeds):
        other_ids = np.delete(np.arange(n), i)
        diff = seeds[other_ids] - s
        dist = np.linalg.norm(diff, axis=1)
        normal = diff / dist[:, None]
        offset = -(normal * (seeds[other_ids] + s) / 2).sum(1) + gap / 2
        halfspaces = np.vstack([box, np.c_[normal, offset]])
        hs = HalfspaceIntersection(halfspaces, _inside_point(halfspaces, s))   # seeds closer than gap: s is outside
        pts = hs.intersections
        for j, a, b in zip(other_ids, normal, offset):
            on = np.abs(pts @ a + b) < 1e-9
            on_pts = np.unique(np.round(pts[on], 10), axis=0)
            if len(on_pts) >= 3:
                faces_of[(i, int(j))] = (on_pts.mean(0), _polygon_area(on_pts, a))
        chunks.append(_outward_hull(pts))
    bonds = []
    for (i, j), (ci, ai) in sorted(faces_of.items()):
        if i < j and (j, i) in faces_of:
            cj, aj = faces_of[(j, i)]
            bonds.append((i, j, (ci + cj) / 2, min(ai, aj)))
    return chunks, bonds
