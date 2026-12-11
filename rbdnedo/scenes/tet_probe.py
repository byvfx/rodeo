"""Phase 0.3 scenes: rigid-ish bodies as stiff tet meshes for NeDO unchanged.

Each builder returns a `TetScene`: world-space rest/initial vertices, tets, and per-vertex / per-tet
body ids. All bodies sit above a static ground whose top face is y = 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .tetmesh import cuboid_tets, random_rotation, tetrahedralize_surface
from .voronoi import voronoi_box


@dataclass
class TetScene:
    rest: np.ndarray            # (V, 3) world-space, also the initial positions
    tets: np.ndarray            # (T, 4)
    vertex_body: np.ndarray     # (V,)
    tet_body: np.ndarray        # (T,)
    meta: dict = field(default_factory=dict)

    @property
    def num_bodies(self) -> int:
        return int(self.vertex_body.max()) + 1


def _assemble(parts: list[tuple[np.ndarray, np.ndarray]], meta: dict) -> TetScene:
    verts, tets, vb, tb = [], [], [], []
    offset = 0
    for b, (v, t) in enumerate(parts):
        verts.append(v)
        tets.append(t + offset)
        vb.append(np.full(len(v), b))
        tb.append(np.full(len(t), b))
        offset += len(v)
    return TetScene(np.concatenate(verts), np.concatenate(tets), np.concatenate(vb), np.concatenate(tb), meta)


def _rot_xyz(degrees) -> np.ndarray:
    r = np.eye(3)
    for axis, d in enumerate(degrees):
        c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
        m = np.eye(3)
        i, j = [k for k in range(3) if k != axis]
        m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
        r = m @ r
    return r


def single_cube(size=0.1, cells=3, drop_height=0.3, tilt_degrees=(20.0, 0.0, 35.0), **_) -> TetScene:
    v, t = cuboid_tets(cells, size)
    v = v @ _rot_xyz(tilt_degrees).T
    v[:, 1] += drop_height - v[:, 1].min()
    return _assemble([(v, t)], {"top_body": 0, "rest_top_height": size / 2})


def cube_stack(count=5, size=0.1, cells=3, gap=0.004, yaw_jitter_deg=0.0, seed=0, **_) -> TetScene:
    v0, t = cuboid_tets(cells, size)
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(count):
        v = v0 @ _rot_xyz((0.0, rng.uniform(-1, 1) * yaw_jitter_deg, 0.0)).T if yaw_jitter_deg else v0.copy()
        v[:, 1] += gap + size / 2 + i * (size + gap)
        parts.append((v, t))
    # Expected centroid height of the top cube once settled (gaps closed).
    return _assemble(parts, {"top_body": count - 1, "rest_top_height": size / 2 + (count - 1) * size})


def voronoi_pile(count=50, extents=(0.4, 0.4, 0.4), seed=0, tets_per_chunk=40, spacing_pad=0.01,
                 base_height=0.02, **_) -> TetScene:
    rng = np.random.default_rng(seed)
    chunks = voronoi_box(count, extents, seed)
    parts, radii = [], []
    for verts, faces in chunks:
        c = verts.mean(0)
        hull_vol = abs(np.einsum("ij,ij->i", verts[faces[:, 0]] - c,
                                 np.cross(verts[faces[:, 1]] - c, verts[faces[:, 2]] - c)).sum()) / 6
        nodes, elems = tetrahedralize_surface(verts - c, faces, max_volume=hull_vol / tets_per_chunk)
        nodes = nodes @ random_rotation(rng).T
        parts.append((nodes, elems))
        radii.append(np.linalg.norm(nodes, axis=1).max())
    pitch = 2 * max(radii) + spacing_pad
    side = math.ceil(math.sqrt(count / 3))  # ~3 layers
    placed = []
    for i, (nodes, elems) in enumerate(parts):
        layer, k = divmod(i, side * side)
        gx, gz = divmod(k, side)
        # Bounding spheres (centred at the local origin) sit in disjoint pitch-sized cells; jitter stays
        # inside each chunk's own slack so no two chunks overlap at t=0.
        slack = pitch / 2 - radii[i] - spacing_pad / 2
        centre = np.array([(gx - (side - 1) / 2) * pitch,
                           base_height + pitch / 2 + layer * pitch,
                           (gz - (side - 1) / 2) * pitch])
        centre += rng.uniform(-1, 1, 3) * max(slack, 0.0) * np.array([1, 0, 1])
        placed.append((nodes + centre, elems))
    return _assemble(placed, {"top_body": None, "pitch": pitch})


BUILDERS = {"cube": single_cube, "stack": cube_stack, "pile": voronoi_pile}


def build(params: dict) -> TetScene:
    params = dict(params)
    return BUILDERS[params.pop("kind")](**params)
