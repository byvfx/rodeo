"""Closed, outward-wound triangle meshes for affine bodies. Everything is seeded and deterministic."""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

Mesh = tuple[np.ndarray, np.ndarray]  # (vertices (n,3) float64, faces (f,3) int64)


def refine(vertices: np.ndarray, faces: np.ndarray, max_edge: float | None) -> Mesh:
    """Subdivide until no edge is longer than `max_edge` (contact is sampled at vertices and edges)."""
    if max_edge is None:
        return np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    v, f = trimesh.remesh.subdivide_to_size(np.asarray(vertices, np.float64), np.asarray(faces, np.int64), max_edge)
    m = trimesh.Trimesh(v, f, process=True)  # merge duplicated vertices created by the subdivision
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def transform(mesh: Mesh, rotation: np.ndarray | None = None, translation=(0, 0, 0)) -> Mesh:
    v, f = mesh
    if rotation is not None:
        v = v @ np.asarray(rotation).T
    return v + np.asarray(translation, np.float64), f


def box(extents, max_edge: float | None = None) -> Mesh:
    m = trimesh.creation.box(extents=extents)
    return refine(m.vertices, m.faces, max_edge)


def convex_hull(points: np.ndarray, max_edge: float | None = None) -> Mesh:
    hull = ConvexHull(points)
    verts = points[hull.vertices]
    remap = -np.ones(len(points), np.int64)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    faces = remap[hull.simplices]
    c = verts.mean(0)
    tri = verts[faces]
    inward = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * (tri[:, 0] - c)).sum(1) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return refine(verts, faces, max_edge)


def random_convex(rng: np.random.Generator, radius: float, points: int = 12, max_edge: float | None = None) -> Mesh:
    """Convex hull of random points on a squashed sphere: a generic rubble piece."""
    p = rng.normal(size=(points, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    p *= radius * rng.uniform(0.6, 1.0, size=(points, 1)) * rng.uniform(0.6, 1.0, size=3)
    return convex_hull(p, max_edge)


def yaw(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
