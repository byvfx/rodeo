"""Scene files written by a DCC (Houdini first: tools/houdini/rodeo_scene.py) and read by the solver.

One `.npz`, plain arrays (B pieces, N points, F triangles, K constraints):

    names (B,) str            piece names (the packed primitives' `name`)
    points (N,3) float64      world positions at the start frame
    triangles (F,3) int64     indices into `points`, outward winding
    point_piece (N,) int64    piece of each point
    active (B,) int           0: the piece does not move (Houdini's `active`)
    density (B,) float64      kg/m³
    v, w (B,3) float64        initial linear and angular velocity (Houdini's `v`, `w`)
    c_a, c_b (K,) int64       pieces of each constraint; −1: the world
    c_point (K,3) float64     where the constraint holds (the middle of its two anchors)
    c_name (K,) str           `constraint_name` (only "Glue" is read so far)
    c_strength (K,) float64   the `strength` primitive attribute: a multiplier, −1 = unbreakable; nan = absent
    c_area (K,) float64       the `area` primitive attribute [m²]; nan = absent
    fps () float64

Up is +y, metres, kilograms, seconds.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import HalfspaceIntersection, cKDTree

from ..scenes.voronoi import _inside_point, _outward_hull

KEYS = ("names", "points", "triangles", "point_piece", "active", "density", "v", "w",
        "c_a", "c_b", "c_point", "c_name", "c_strength", "c_area", "fps")


class NothingLeft(ValueError):
    """A piece, or a part of one, is thinner than twice the inset."""


def save_scene(path, **arrays) -> Path:
    missing = [k for k in KEYS if k not in arrays]
    if missing:
        raise ValueError(f"scene is missing {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(arrays[k]) for k in KEYS})
    return path


def load_scene(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        missing = [k for k in KEYS if k not in f.files]
        if missing:
            raise ValueError(f"{path}: not a scene file, missing {missing}")
        scene = {k: f[k] for k in KEYS}
    b, n = len(scene["names"]), len(scene["points"])
    if len(set(map(str, scene["names"]))) != b:
        raise ValueError("piece names are not unique")
    if scene["point_piece"].shape != (n,) or (b and not (0 <= scene["point_piece"].min() and scene["point_piece"].max() < b)):
        raise ValueError("point_piece does not match names and points")
    if len(scene["triangles"]) and scene["triangles"].max() >= n:
        raise ValueError("a triangle refers to a point that is not there")
    if len(scene["c_a"]) and (scene["c_a"].min() < 0 or max(scene["c_a"].max(), scene["c_b"].max()) >= b):
        raise ValueError("a constraint refers to a piece that is not there")
    return scene


def piece_meshes(scene) -> list:
    """[(vertices (n,3), triangles (f,3) local indices)] per piece."""
    pp, tri = scene["point_piece"], scene["triangles"]
    tri_piece = pp[tri[:, 0]]
    if not (pp[tri] == tri_piece[:, None]).all():
        raise ValueError("a triangle joins points of two pieces")
    local = np.zeros(len(pp), np.int64)
    out = []
    for b in range(len(scene["names"])):
        ids = np.flatnonzero(pp == b)
        local[ids] = np.arange(len(ids))
        out.append((scene["points"][ids].astype(np.float64), local[tri[tri_piece == b]]))
    return out


def _face_planes(v: np.ndarray, triangles: np.ndarray, tol: float) -> np.ndarray:
    """Outward planes [n, −n·x] (P,4) of a surface, one per flat face: largest triangles first, a triangle that
    lies in a plane already taken (within `tol`) adds none."""
    n = np.cross(v[triangles[:, 1]] - v[triangles[:, 0]], v[triangles[:, 2]] - v[triangles[:, 0]])
    length = np.linalg.norm(n, axis=1)
    planes = np.zeros((0, 4))
    for f in np.argsort(-length, kind="stable"):
        if length[f] <= 1e-14 * max(1.0, length.max()):
            break
        normal, corners = n[f] / length[f], v[triangles[f]]
        if not ((planes[:, :3] @ normal > 0.99) & (np.abs(planes[:, :3] @ corners.T + planes[:, 3:]) < tol).all(1)).any():
            planes = np.vstack([planes, np.r_[normal, -(corners @ normal).mean()]])
    return planes


def _merged(points: np.ndarray, tol: float) -> np.ndarray:
    """`points` without repeats closer than `tol`."""
    near = cKDTree(points).sparse_distance_matrix(cKDTree(points), tol, output_type="coo_matrix")
    near.data[:] = 1.0                                              # a distance of 0 would not count as a link
    return points[np.unique(connected_components(near, directed=False)[1], return_index=True)[1]]


def _closed_parts(v: np.ndarray, triangles: np.ndarray) -> list:
    """The separate closed surfaces of a piece as [(vertices, triangles)]; the piece itself, as one entry, when any of
    them is open or faces inward (a cavity), because it is then no solid of its own."""
    link = coo_matrix((np.ones(2 * len(triangles)), (triangles[:, [0, 1]].ravel(), triangles[:, [1, 2]].ravel())), (len(v),) * 2)
    label = connected_components(link, directed=False)[1][triangles[:, 0]]
    parts = []
    for k in np.unique(label):
        ids, local = np.unique(triangles[label == k], return_inverse=True)
        p, t = v[ids], local.reshape(-1, 3)
        edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        closed = np.array_equal(np.unique(edges, axis=0), np.unique(edges[:, ::-1], axis=0))
        c = p - p.mean(0)
        if not closed or np.einsum("ij,ij->i", c[t[:, 0]], np.cross(c[t[:, 1]], c[t[:, 2]])).sum() <= 0:
            return [(v, triangles)]
        parts.append((p, t))
    return parts


def _inset_parts(parts: list, distance: float) -> tuple[np.ndarray, np.ndarray]:
    points, faces, offset = [], [], 0
    for p, t in parts:
        try:
            p, t = inset(p, t, distance)
        except NothingLeft:
            continue
        points.append(p), faces.append(t + offset)
        offset += len(p)
    if not points:
        raise NothingLeft(f"nothing is left of a piece after moving its faces {distance} m inward")
    return np.concatenate(points), np.concatenate(faces)


def inset(vertices: np.ndarray, triangles: np.ndarray, distance: float) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, triangles) of the piece with every face moved inward by `distance`. Fractured pieces touch;
    contact here needs a gap of at least twice the contact radius between surfaces at the start.

    A convex piece is rebuilt from its moved face planes, so a small face may shrink to nothing and is then gone.
    A piece made of several closed parts (a convex decomposition) is treated part by part; a part too thin to survive
    is dropped, as long as one is left.
    Any other piece keeps its triangles and only its vertices move; ValueError when that would fold it."""
    v, triangles = np.asarray(vertices, np.float64), np.asarray(triangles, np.int64)
    if distance <= 0:
        return v.copy(), triangles.copy()
    parts = _closed_parts(v, triangles)
    if len(parts) > 1:
        return _inset_parts(parts, distance)
    size = float(np.ptp(v, axis=0).max())
    planes = _face_planes(v, triangles, 1e-4 * size)
    if (v @ planes[:, :3].T + planes[:, 3]).max() < 1e-4 * size:    # convex, up to single-precision positions
        moved = planes + [0.0, 0.0, 0.0, distance]
        try:
            inside = _inside_point(moved, v.mean(0))
        except ValueError:
            raise NothingLeft(f"nothing is left of a piece after moving its faces {distance} m inward") from None
        return _outward_hull(_merged(HalfspaceIntersection(moved, inside).intersections, 1e-6 * size))

    def normals(x):
        return np.cross(x[triangles[:, 1]] - x[triangles[:, 0]], x[triangles[:, 2]] - x[triangles[:, 0]])

    n = normals(v)
    length = np.linalg.norm(n, axis=1)
    keep = length > 1e-14 * max(1.0, float(length.max(initial=0.0)))
    unit = n[keep] / length[keep, None]
    out = v.copy()
    incident = [[] for _ in range(len(v))]
    for f, tri in enumerate(triangles[keep]):
        for i in tri:
            incident[i].append(f)
    for i, fs in enumerate(incident):
        if not fs:
            continue
        around = np.unique(np.round(unit[fs], 6), axis=0)
        # the smallest move that shifts every incident plane by `distance`
        out[i] = v[i] + np.linalg.lstsq(around, -distance * np.ones(len(around)), rcond=1e-6)[0]
    if ((normals(out)[keep] * unit).sum(1) <= 0).any():
        raise ValueError(f"a piece that is not convex folds when its faces move {distance} m inward; use a smaller inset")
    return out, triangles.copy()


def glue_columns(scene, volumes, *, stiffness_per_area: float, strength_per_area: float = np.inf,
                 damping: float = 0.0, impact_strength_per_area: float = np.inf, half_life: float = np.inf,
                 propagation_rate: float = 0.0) -> dict | None:
    """The scene's glue constraints as the per-constraint lists `rodeo.scenes.fracture.build_constraints` takes
    (None without glue). Stiffness and strength are per area as in the Phase 3 scenes.

    Area of a constraint: its `area` attribute, else the smaller piece's volume^(2/3) shared among the
    constraints of that pair of pieces (our rule: a Houdini constraint network carries no area).
    Strength: `strength_per_area` × area × the `strength` attribute (absent: 1; negative: unbreakable, as in
    Houdini)."""
    from ..scenes.fracture import COLUMNS

    name = np.char.lower(scene["c_name"].astype(str))
    rows = np.flatnonzero((name == "glue") | (name == ""))
    if not len(rows):
        return None
    a, b = scene["c_a"][rows], scene["c_b"][rows]
    volumes = np.asarray(volumes, np.float64)
    face = np.where(b >= 0, np.minimum(volumes[a], volumes[np.maximum(b, 0)]), volumes[a]) ** (2.0 / 3.0)
    pair = np.stack([np.minimum(a, b), np.maximum(a, b)], 1)
    _, inverse, count = np.unique(pair, axis=0, return_inverse=True, return_counts=True)
    area = np.where(np.isnan(scene["c_area"][rows]), face / count[inverse.reshape(-1)], scene["c_area"][rows])
    factor = np.nan_to_num(scene["c_strength"][rows], nan=1.0)
    factor = np.where(factor < 0, np.inf, factor)
    with np.errstate(invalid="ignore"):
        strength = np.where(np.isinf(factor) | np.isinf(strength_per_area), np.inf, strength_per_area * area * factor)
        blow = np.where(np.isinf(factor) | np.isinf(impact_strength_per_area), np.inf,
                        impact_strength_per_area * area * factor)
    r2 = area / np.pi
    k = len(rows)
    columns = {key: [default] * k for key, default in COLUMNS.items()}
    columns.update(stiffness=list(stiffness_per_area * area), rest=[0.0] * k, damping=[float(damping)] * k,
                   rot_stiffness=list(stiffness_per_area * area * r2 / 4), strength=list(strength),
                   rot_strength=list(strength * np.sqrt(r2) / 2), impact_strength=list(blow),
                   half_life=[float(half_life)] * k, propagation_rate=[float(propagation_rate)] * k)
    points = [p for p in scene["c_point"][rows].astype(np.float64)]
    return {"a": [int(i) for i in a], "b": [int(i) for i in b], "points_a": points, "points_b": points, **columns}
