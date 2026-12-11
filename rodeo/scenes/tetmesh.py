"""Tetrahedral meshes for the Phase 0 stiff-tet probe.

Cubes use a structured Kuhn split (6 tets per cell; no external tool needed).
Arbitrary closed convex surfaces (Voronoi chunks) go through TetGen (`pip install tetgen`).
"""
from __future__ import annotations

import numpy as np


def cuboid_tets(n: int, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Kuhn-split cube with `n` cells per side, centred at the origin. Returns (vertices, tets)."""
    cell = size / n
    ids = np.arange((n + 1) ** 3).reshape(n + 1, n + 1, n + 1)
    g = np.stack(np.meshgrid(*(np.arange(n + 1),) * 3, indexing="ij"), -1).reshape(-1, 3)
    verts = g.astype(np.float64) * cell - size / 2
    cells = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        corner = cells.copy()
        corners = [cells]
        for axis in order:
            corner = corner.copy()
            corner[:, axis] += 1
            corners.append(corner)
        tets.append(np.stack([ids[c[:, 0], c[:, 1], c[:, 2]] for c in corners], axis=1))
    return verts, orient_tets(verts, np.concatenate(tets))


def orient_tets(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Flip tets so every signed volume is positive (NeDO's TetModelBuilder requires it)."""
    tets = tets.copy()
    e = verts[tets[:, 1:]] - verts[tets[:, :1]]
    flip = np.linalg.det(e) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return tets


def tetrahedralize_surface(verts: np.ndarray, faces: np.ndarray, max_volume: float,
                           min_ratio: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Quality tetrahedralization of a closed triangle surface with TetGen."""
    import tetgen

    tg = tetgen.TetGen(np.asarray(verts, np.float64), np.asarray(faces, np.int32))
    out = tg.tetrahedralize(order=1, minratio=min_ratio, maxvolume=max_volume, quality=True, verbose=0)
    nodes, elems = out[0], out[1]
    nodes = np.asarray(nodes, np.float64)
    elems = np.asarray(elems, np.int64)
    used = np.unique(elems)
    remap = -np.ones(len(nodes), np.int64)
    remap[used] = np.arange(len(used))
    nodes, elems = nodes[used], remap[elems]
    elems = orient_tets(nodes, elems)
    vol = np.linalg.det(nodes[elems[:, 1:]] - nodes[elems[:, :1]]) / 6
    elems = elems[vol > 1e-12 * max(vol.max(), 1e-30)]
    return nodes, elems


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
