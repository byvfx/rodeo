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
    c_name (K,) str           `constraint_name` ("Glue" and "Soft" are read)
    c_strength (K,) float64   the `strength` primitive attribute (−1 = unbreakable; nan = absent): a multiplier of the
                              solver's glue strength, or with `houdini_glue` Houdini's glue impulse [N·s]
    c_area (K,) float64       the `area` primitive attribute [m²]; nan = absent
    fps () float64

Optional, written since 2026-12-21 (`load_scene` fills them in for older files): the constraint primitive attributes
that Houdini's RBD Constraint Properties write, as `ca_<attribute>` (K,): the numbers in HOUDINI_NUMBERS (nan where a
constraint does not have one) and the strings in HOUDINI_STRINGS ("" where absent).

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
# Houdini's constraint attributes that the bridge reads (glue impulse rule, Soft constraints, next constraints)
HOUDINI_NUMBERS = ("restlength", "stiffness", "dampingratio", "enableangular", "angularstiffness", "angulardampingratio",
                   "enableplasticity", "plasticthreshold", "plasticthresholdratio", "plasticrate", "plastichardening",
                   "enableangularplasticity", "angularplasticthreshold", "angularplasticrate", "angularplastichardening",
                   "impulse_halflife", "propagate_rate", "propagationiterations")
HOUDINI_STRINGS = ("constraint_type", "next_constraint_name", "next_constraint_type")
OPTIONAL = tuple("ca_" + n for n in HOUDINI_NUMBERS + HOUDINI_STRINGS)


class NothingLeft(ValueError):
    """A piece, or a part of one, is thinner than twice the inset."""


def save_scene(path, **arrays) -> Path:
    missing = [k for k in KEYS if k not in arrays]
    if missing:
        raise ValueError(f"scene is missing {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(arrays[k]) for k in KEYS + OPTIONAL if k in arrays})
    return path


def load_scene(path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        missing = [k for k in KEYS if k not in f.files]
        if missing:
            raise ValueError(f"{path}: not a scene file, missing {missing}")
        scene = {k: f[k] for k in KEYS}
        k = len(scene["c_a"])
        for name in HOUDINI_NUMBERS:
            scene["ca_" + name] = f["ca_" + name].astype(np.float64) if "ca_" + name in f.files else np.full(k, np.nan)
        for name in HOUDINI_STRINGS:
            scene["ca_" + name] = f["ca_" + name].astype(str) if "ca_" + name in f.files else np.full(k, "", dtype=str)
        if any(len(scene[key]) != k for key in OPTIONAL):
            raise ValueError(f"{path}: a constraint attribute column does not have one value per constraint")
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


def _hull_planes(v: np.ndarray, triangles: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """The convex hull's outward planes where the surface is that hull, else `planes`. A part of a convex
    decomposition can be nearly flat, with triangles so thin that their own planes point the wrong way
    (a 0.2 cm³ part of the 19.5 bending tube, 2026-12-21)."""
    from scipy.spatial import ConvexHull, QhullError
    a, b, c = (v[triangles[:, k]] for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    try:
        hull = ConvexHull(v)
    except QhullError:
        return planes
    on_surface = (v @ hull.equations[:, :3].T + hull.equations[:, 3]).max(1) > -1e-4 * float(np.ptp(v, axis=0).max())
    if on_surface.all() and abs(volume - hull.volume) <= 1e-3 * hull.volume:
        return hull.equations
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
    if (v @ planes[:, :3].T + planes[:, 3]).max() >= 1e-4 * size:
        planes = _hull_planes(v, triangles, planes)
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


def glue_rows(scene) -> np.ndarray:
    name = np.char.lower(scene["c_name"].astype(str))
    return np.flatnonzero((name == "glue") | (name == ""))


def glue_columns(scene, volumes, *, stiffness_per_area: float, strength_per_area: float = np.inf,
                 damping: float = 0.0, impact_strength_per_area: float = np.inf, half_life: float = np.inf,
                 propagation_rate: float = 0.0, houdini: bool = False) -> dict | None:
    """The scene's glue constraints as the per-constraint lists `rodeo.scenes.fracture.build_constraints` takes
    (None without glue), in the order of `glue_rows`. Stiffness and strength are per area as in the Phase 3 scenes.

    Area of a constraint: its `area` attribute, else the smaller piece's volume^(2/3) shared among the
    constraints of that pair of pieces (our rule: a Houdini constraint network carries no area).
    Strength: `strength_per_area` × area × the `strength` attribute (absent: 1; negative: unbreakable, as in
    Houdini).

    `houdini`: the bond breaks as Houdini's glue does, only by the impulse of hits: the `strength` attribute is that
    impulse [N·s] (absent or negative: never), with the constraint's own `impulse_halflife` and `propagate_rate` (else
    the settings here); `strength_per_area` and `impact_strength_per_area` are not used. Use it with
    `impact_rule = "houdini"` on the set."""
    from ..scenes.fracture import COLUMNS

    rows = glue_rows(scene)
    if not len(rows):
        return None
    a, b = scene["c_a"][rows], scene["c_b"][rows]
    volumes = np.asarray(volumes, np.float64)
    face = np.where(b >= 0, np.minimum(volumes[a], volumes[np.maximum(b, 0)]), volumes[a]) ** (2.0 / 3.0)
    pair = np.stack([np.minimum(a, b), np.maximum(a, b)], 1)
    _, inverse, count = np.unique(pair, axis=0, return_inverse=True, return_counts=True)
    area = np.where(np.isnan(scene["c_area"][rows]), face / count[inverse.reshape(-1)], scene["c_area"][rows])
    k = len(rows)
    if houdini:
        given = scene["c_strength"][rows]
        blow = np.where(np.isnan(given) | (given < 0), np.inf, given)
        strength = np.full(k, np.inf)
        halves = np.where(np.isnan(scene["ca_impulse_halflife"][rows]), half_life, scene["ca_impulse_halflife"][rows])
        rates = np.where(np.isnan(scene["ca_propagate_rate"][rows]), propagation_rate, scene["ca_propagate_rate"][rows])
    else:
        factor = np.nan_to_num(scene["c_strength"][rows], nan=1.0)
        factor = np.where(factor < 0, np.inf, factor)
        with np.errstate(invalid="ignore"):
            strength = np.where(np.isinf(factor) | np.isinf(strength_per_area), np.inf, strength_per_area * area * factor)
            blow = np.where(np.isinf(factor) | np.isinf(impact_strength_per_area), np.inf,
                            impact_strength_per_area * area * factor)
        halves, rates = np.full(k, float(half_life)), np.full(k, float(propagation_rate))
    r2 = area / np.pi
    columns = {key: [default] * k for key, default in COLUMNS.items()}
    columns.update(stiffness=list(stiffness_per_area * area), rest=[0.0] * k, damping=[float(damping)] * k,
                   rot_stiffness=list(stiffness_per_area * area * r2 / 4), strength=list(strength),
                   rot_strength=list(strength * np.sqrt(r2) / 2), impact_strength=list(blow),
                   half_life=list(halves), propagation_rate=list(rates))
    points = [p for p in scene["c_point"][rows].astype(np.float64)]
    return {"a": [int(i) for i in a], "b": [int(i) for i in b], "points_a": points, "points_b": points, **columns}


def _number(scene, name, rows, default):
    values = scene["ca_" + name][rows]
    return np.where(np.isnan(values), default, values)


def soft_columns(scene, bodies, rows, *, successor: bool = False) -> dict:
    """Houdini Soft constraints for the constraint rows `rows` as the lists `build_constraints` takes: the Soft
    primitives themselves, or with `successor` the Soft constraints that glue rows name as `next_constraint_name`
    (Houdini's RBD Constraint Properties write their settings on the glue primitive; they take over when the glue
    breaks, rested at the pose of that moment, see `rodeo.constraints.switch`).

    Houdini's Bullet Soft Constraint help: `stiffness` is "equivalent to the frequency of a spring", `dampingratio`
    1 is critical damping; `enableangular` overrides both for the rotation part with `angularstiffness` and
    `angulardampingratio` (`rodeo.constraints.types.soft`). Plasticity: `plasticrate` [1/s], `plasticthreshold`
    [m], or with `plasticthresholdratio` that fraction of the rest length, `plastichardening`; for rotation the
    `angular…` ones with the threshold in degrees. The type (`constraint_type`, or `next_constraint_type` for a
    successor) is "all", "position" or "rotation". Rest length: the `restlength` attribute; only 0 is supported here
    (the anchors of a constraint primitive are taken at its middle)."""
    from ..constraints import types
    from ..scenes.fracture import COLUMNS

    rows = np.asarray(rows, np.int64)
    n = len(rows)
    a, b = scene["c_a"][rows], scene["c_b"][rows]
    rest = _number(scene, "restlength", rows, 0.0)
    if (rest != 0).any():
        raise ValueError("a Soft constraint with a rest length is not supported by the bridge yet")
    mass, inertia = types.mass_and_inertia(bodies)
    override = _number(scene, "enableangular", rows, 0.0) != 0
    frequency = _number(scene, "stiffness", rows, 0.0)
    zeta = _number(scene, "dampingratio", rows, 0.0)
    columns = types.soft(mass, inertia, a, b, frequency=frequency, damping_ratio=zeta,
                         angular_frequency=np.where(override, _number(scene, "angularstiffness", rows, 0.0), frequency),
                         angular_damping_ratio=np.where(override, _number(scene, "angulardampingratio", rows, 0.0), zeta))
    kind = np.char.lower(scene["ca_next_constraint_type" if successor else "ca_constraint_type"][rows].astype(str))
    kind = np.where(kind == "", "all", kind)
    if not np.isin(kind, types.KINDS).all():
        raise ValueError(f"a Soft constraint has a type other than {types.KINDS}")
    position, rotation = np.isin(kind, ("all", "position")), np.isin(kind, ("all", "rotation"))
    for key in ("stiffness", "damping"):
        columns[key] = columns[key] * position
    for key in ("rot_stiffness", "rot_damping"):
        columns[key] = columns[key] * rotation
    flow = (_number(scene, "enableplasticity", rows, 0.0) != 0) & (_number(scene, "plasticrate", rows, 0.0) > 0)
    threshold = _number(scene, "plasticthreshold", rows, 0.0)
    threshold = np.where(_number(scene, "plasticthresholdratio", rows, 0.0) != 0, threshold * rest, threshold)
    turn = (_number(scene, "enableangularplasticity", rows, 0.0) != 0) & (_number(scene, "angularplasticrate", rows, 0.0) > 0)
    out = {key: [default] * n for key, default in COLUMNS.items()}
    out.update({key: list(np.asarray(value, np.float64)) for key, value in columns.items()})
    out.update(rest=list(rest),
               plastic_threshold=list(np.where(flow, threshold, np.inf)),
               plastic_rate=list(np.where(flow, _number(scene, "plasticrate", rows, 0.0), 0.0)),
               plastic_hardening=list(_number(scene, "plastichardening", rows, 1.0)),
               rot_plastic_threshold=list(np.where(turn, np.radians(_number(scene, "angularplasticthreshold", rows, 0.0)), np.inf)),
               rot_plastic_rate=list(np.where(turn, _number(scene, "angularplasticrate", rows, 0.0), 0.0)),
               rot_plastic_hardening=list(_number(scene, "angularplastichardening", rows, 1.0)))
    points = [p for p in scene["c_point"][rows].astype(np.float64)]
    return {"a": [int(i) for i in a], "b": [int(i) for i in b], "points_a": points, "points_b": points, **out}


def read_constraints(scene, bodies, glue: dict | None, houdini: bool = False) -> dict:
    """Everything the bridge builds from a scene's constraint network:

        arrays      [lists for `build_constraints`]: glue rows, Soft rows, then the Soft successors of glue rows
        switches    (glue indices, successor indices) into the set built from `arrays`
        iterations  impact propagation rounds (with `houdini`: the largest `propagationiterations` of the glue)
        ignored     {constraint_name or "next <name>": count} of what is not read

    `glue` holds the glue settings (`glue_columns`); None: glue is not read."""
    names = np.char.lower(scene["c_name"].astype(str))
    nexts = np.char.lower(scene["ca_next_constraint_name"].astype(str))
    arrays, ignored = [], {}
    g_rows = glue_rows(scene) if glue is not None else np.zeros(0, np.int64)
    if len(g_rows):
        arrays.append(glue_columns(scene, bodies.volume.cpu().numpy(), houdini=houdini, **glue))
    s_rows = np.flatnonzero(names == "soft")
    if len(s_rows):
        arrays.append(soft_columns(scene, bodies, s_rows))
    has_next = nexts[g_rows] == "soft"
    switches = None
    if has_next.any():
        first = len(g_rows) + len(s_rows)
        arrays.append(soft_columns(scene, bodies, g_rows[has_next], successor=True))
        switches = (np.flatnonzero(has_next), first + np.arange(int(has_next.sum())))
    for n, c in zip(*np.unique(scene["c_name"].astype(str), return_counts=True)):
        if n.lower() not in ("", "glue", "soft"):
            ignored[str(n)] = int(c)
    for n, c in zip(*np.unique(scene["ca_next_constraint_name"].astype(str)[g_rows][~has_next], return_counts=True)):
        if n:
            ignored["next " + str(n)] = int(c)
    iterations = 0
    if houdini and len(g_rows):
        iterations = int(max(np.nan_to_num(scene["ca_propagationiterations"][g_rows], nan=0.0).max(), 0))
    return {"arrays": arrays, "switches": switches, "iterations": iterations, "ignored": ignored}
