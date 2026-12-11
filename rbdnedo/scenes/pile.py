"""Rubble piles: Voronoi pieces of a box/slab/sphere or random convex hulls, dropped from a grid."""
from __future__ import annotations

import math

import numpy as np

from .primitives import Mesh, random_convex, random_rotation, refine
from .voronoi import voronoi_box


def _drop_grid(pieces: list[Mesh], rng, *, layers: int, pad: float, base_height: float) -> list[Mesh]:
    """Place pieces (each centred at its own origin) in disjoint grid cells above the ground."""
    radii = [np.linalg.norm(v, axis=1).max() for v, _ in pieces]
    pitch = 2 * max(radii) + pad
    side = math.ceil(math.sqrt(len(pieces) / layers))
    out = []
    for i, (v, f) in enumerate(pieces):
        layer, k = divmod(i, side * side)
        gx, gz = divmod(k, side)
        slack = max(pitch / 2 - radii[i] - pad / 2, 0.0)
        centre = np.array([(gx - (side - 1) / 2) * pitch, base_height + pitch / 2 + layer * pitch,
                           (gz - (side - 1) / 2) * pitch])
        centre += rng.uniform(-1, 1, 3) * slack * np.array([1, 0, 1])
        out.append((v + centre, f))
    return out


def voronoi_pile(count=50, extents=(0.4, 0.4, 0.4), layers=3, max_edge=0.04, pad=0.01, base_height=0.02,
                 sphere=False, seed=0) -> tuple[list[Mesh], dict]:
    """Voronoi-fracture a box (or the inscribed sphere of it), scatter the pieces and drop them."""
    rng = np.random.default_rng(seed)
    cells = voronoi_box(count if not sphere else int(count * 1.9), extents, seed)
    pieces = []
    for verts, faces in cells:
        c = verts.mean(0)
        if sphere and np.linalg.norm(c / (np.asarray(extents) / 2)) > 1.0:
            continue  # keep cells whose centre lies inside the inscribed ellipsoid
        v, f = refine(verts - c, faces, max_edge)
        pieces.append((v @ random_rotation(rng).T, f))
    return _drop_grid(pieces, rng, layers=layers, pad=pad, base_height=base_height), {"kind": "pile", "top_body": None}


def hull_pile(count=50, radius=0.06, layers=3, max_edge=0.04, pad=0.01, base_height=0.02, seed=0):
    rng = np.random.default_rng(seed)
    pieces = [random_convex(rng, radius, max_edge=max_edge) for _ in range(count)]
    return _drop_grid(pieces, rng, layers=layers, pad=pad, base_height=base_height), {"kind": "pile", "top_body": None}
