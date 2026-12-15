"""Random training scenes and packing of several scenes ("worlds") into one body set.

Worlds sit on a grid on the shared ground plane, far enough apart never to touch, so one `AbdProblem`
evaluates all of them in a single gradient call. Everything is seeded.
"""
from __future__ import annotations

import math

import numpy as np

from .pile import _drop_grid
from .primitives import Mesh, box, random_convex, random_rotation, refine, transform, yaw
from .voronoi import voronoi_box, voronoi_fracture
from .wall import brick_wall

EDGE_FRACTION = 0.35      # triangle edge ≤ this fraction of a piece's size (≈ the benchmark's 0.035 m on 0.1 m boxes)
MIN_GAP = 0.0022          # start gaps just outside the 2 mm contact radius


def random_stack(rng: np.random.Generator, count: int | None = None, max_count: int = 20) -> tuple[list[Mesh], dict]:
    """Boxes of varying size stacked on the ground, with random yaw and small sideways offsets."""
    count = int(rng.integers(2, max_count + 1)) if count is None else count
    size = rng.uniform(0.06, 0.2)
    gap = rng.uniform(MIN_GAP, 0.004)
    yaw_max = rng.choice([0.0, 3.0, 15.0])
    shift = rng.choice([0.0, 0.03, 0.08]) * size
    meshes, y = [], 0.0
    for _ in range(count):
        ext = size * np.array([rng.uniform(0.8, 1.25), rng.uniform(0.5, 1.3), rng.uniform(0.8, 1.25)])
        rot = yaw(rng.uniform(-1, 1) * yaw_max) if yaw_max else None
        centre = [rng.uniform(-1, 1) * shift, y + gap + ext[1] / 2, rng.uniform(-1, 1) * shift]
        meshes.append(transform(box(ext, EDGE_FRACTION * size), rot, centre))
        y += gap + ext[1]
    return meshes, {"kind": "stack", "count": count}


def random_wall(rng: np.random.Generator) -> tuple[list[Mesh], dict]:
    rows, cols = int(rng.integers(2, 7)), int(rng.integers(2, 6))
    ly = rng.uniform(0.05, 0.12)
    brick = (ly * rng.uniform(1.6, 2.4), ly, ly * rng.uniform(0.8, 1.2))
    meshes, _ = brick_wall(rows, cols, brick, gap=rng.uniform(MIN_GAP, 0.004), max_edge=EDGE_FRACTION * ly)
    return meshes, {"kind": "wall", "rows": rows, "cols": cols}


def random_pile(rng: np.random.Generator, max_count: int = 30, max_layers: int = 3) -> tuple[list[Mesh], dict]:
    """Convex rubble (random hulls or Voronoi cells of a box) dropped from a low grid."""
    count = int(rng.integers(4, max_count + 1))
    layers = int(rng.integers(1, max_layers + 1))
    if rng.random() < 0.6:
        radius = rng.uniform(0.04, 0.09)
        pieces = [random_convex(rng, radius, max_edge=0.6 * radius) for _ in range(count)]
        kind = "hull_pile"
    else:
        extent = rng.uniform(0.2, 0.4)
        cells = voronoi_box(count, (extent,) * 3, int(rng.integers(1 << 30)))
        edge = 0.45 * extent / count ** (1 / 3)
        pieces = []
        for verts, faces in cells:
            v, f = refine(verts - verts.mean(0), faces, edge)
            pieces.append((v @ random_rotation(rng).T, f))
        kind = "voronoi_pile"
    meshes = _drop_grid(pieces, rng, layers=layers, pad=0.01, base_height=rng.uniform(0.004, 0.15))
    return meshes, {"kind": kind, "count": len(meshes)}


def random_drop(rng: np.random.Generator) -> tuple[list[Mesh], dict]:
    """One to three tilted boxes above the ground, side by side."""
    count = int(rng.integers(1, 4))
    meshes = []
    for i in range(count):
        size = rng.uniform(0.05, 0.2)
        ext = size * rng.uniform(0.6, 1.3, 3)
        v, f = transform(box(ext, EDGE_FRACTION * size), random_rotation(rng))
        v = v + [(i - (count - 1) / 2) * 0.5, rng.uniform(0.003, 0.4) - v[:, 1].min(), 0]
        meshes.append((v, f))
    return meshes, {"kind": "drop", "count": count}


def random_glued(rng: np.random.Generator) -> tuple[list[Mesh], dict]:
    """A Voronoi-fractured slab, glued across every gap (Phase 3). Either standing on the ground (base pinned
    or not, with or without a ball thrown at it) or tilted and dropped. Glue stiffness and strength are drawn
    per world and returned in meta["spec"] (see `fracture.constraint_arrays`)."""
    count = int(rng.integers(3, 25))
    extents = np.array([rng.uniform(0.25, 0.8), rng.uniform(0.2, 0.6), rng.uniform(0.06, 0.15)])
    chunks, bonds = voronoi_fracture(count, tuple(extents), int(rng.integers(1 << 30)), 0.005)
    edge = 0.45 * float(extents.prod() / count) ** (1 / 3)
    anchors = np.array([b[2] for b in bonds]).reshape(-1, 3)
    pins, factor = [], [1.0] * len(chunks)
    if rng.random() < 0.6:                                   # standing
        clearance = 0.0025
        lift = np.array([0.0, extents[1] / 2 + clearance, 0.0])
        meshes = [transform(refine(v, f, edge), None, lift) for v, f in chunks]
        anchors = anchors + lift
        if rng.random() < 0.5:
            for i, (v, _) in enumerate(meshes):
                low = v[v[:, 1] < clearance + 1e-6]
                if len(low) >= 3:
                    pins.append((i, low.mean(0)))
        velocity = np.zeros((len(meshes), 3))
        if rng.random() < 0.6:
            import trimesh
            radius = rng.uniform(0.05, 0.1)
            ball = trimesh.creation.icosphere(subdivisions=2, radius=radius)
            start = [rng.uniform(-0.3, 0.3) * extents[0], rng.uniform(0.3, 0.8) * extents[1] + radius,
                     extents[2] / 2 + radius + rng.uniform(0.05, 0.25)]
            meshes.append((np.asarray(ball.vertices) + start, np.asarray(ball.faces)))
            velocity = np.vstack([velocity, [0.0, 0.0, -rng.uniform(2.0, 8.0)]])
            factor.append(3.0)
        mode = "stand"
    else:                                                    # tilted and dropped
        rot = random_rotation(rng)
        meshes = [transform(refine(v, f, edge), rot) for v, f in chunks]
        low = min(v[:, 1].min() for v, _ in meshes)
        lift = np.array([0.0, rng.uniform(0.01, 0.4) - low, 0.0])
        meshes = [(v + lift, f) for v, f in meshes]
        anchors = anchors @ rot.T + lift
        velocity = np.zeros((len(meshes), 3))
        mode = "drop"
    strength = float("inf") if rng.random() < 0.5 else 10.0 ** rng.uniform(3.5, 5.0)
    spec = {"glue": {"stiffness_per_area": 10.0 ** rng.uniform(6.3, 8.3), "strength_per_area": strength,
                     "pin_strength_factor": 4.0}}
    meta = {"kind": f"glued_{mode}", "count": len(meshes), "velocity": velocity, "density_factor": factor,
            "glue": {"a": [b[0] for b in bonds], "b": [b[1] for b in bonds], "points": anchors,
                     "area": np.array([b[3] for b in bonds])},
            "pins": {"a": [p[0] for p in pins], "points": np.array([p[1] for p in pins]).reshape(-1, 3)},
            "spec": spec}
    return meshes, meta


def random_springs(rng: np.random.Generator) -> tuple[list[Mesh], dict]:
    """Boxes hanging from the world on springs, and a chain of boxes joined by springs (Phase 3)."""
    from .fracture import spring_rig
    meshes, meta = spring_rig(size=rng.uniform(0.06, 0.1), rest=rng.uniform(0.08, 0.15), chain=int(rng.integers(2, 5)))  # ≤ 2.2 m wide
    meta = {**meta, "kind": "springs", "count": len(meshes),
            "spec": {"spring": {"stiffness": 10.0 ** rng.uniform(2.0, 3.5), "damping": rng.uniform(0.0, 5.0)}}}
    return meshes, meta


def random_jointed(rng: np.random.Generator) -> tuple[list[Mesh], dict]:
    """A chain of bars on joints of one kind (cone twist, ball, hinge with or without limits, fixed), hung
    from the world by its first bar or lying free just above the ground, or the slider rig (Phase 3). Limits
    and stiffness are drawn per world (meta["spec"], see `fracture.make_joints`); in half of the worlds the two
    bars of a joint do not collide with each other."""
    from ..constraints import joint as J
    from .fracture import slider_rig
    spec_common = {"factor": 10.0 ** rng.uniform(2.0, 3.0), "collide": bool(rng.random() < 0.5)}
    if rng.random() < 0.15:
        meshes, meta = slider_rig(size=rng.uniform(0.06, 0.1))
        return meshes, {**meta, "kind": "jointed_slider", "count": len(meshes), "spec": {"slider": {"factor": spec_common["factor"]}}}
    links = int(rng.integers(2, 9))
    extents = np.array([rng.uniform(0.12, 0.25), rng.uniform(0.04, 0.07), rng.uniform(0.04, 0.07)])
    gap = rng.uniform(0.01, 0.03)
    hung = rng.random() < 0.6
    height = rng.uniform(0.3, 1.5) if hung else extents[1] / 2 + rng.uniform(0.01, 0.3)
    bar = refine(*box(list(extents)), 0.6 * float(extents.max()))
    meshes, a, b, pts = [], [], [], []
    for i in range(links):
        c = np.array([i * (extents[0] + gap), height, 0.0])
        meshes.append(transform(bar, None, c))
        if i > 0 or hung:
            a.append(i), b.append(i - 1), pts.append(c + [-(extents[0] + gap) / 2, 0, 0])
    kind = str(rng.choice(["cone_twist", "ball", "hinge", "hinge", "fixed"]))
    group = {"kind": kind, "a": a, "b": b, "points": np.array(pts).reshape(-1, 3), "twist_axis": [1.0, 0, 0],
             "up_axis": [0, 1.0, 0]}
    spec = {"six_axis": dict(spec_common)}
    if kind == "cone_twist":
        spec = {"cone_twist": {**spec_common, "max_twist": rng.uniform(5, 30), "max_up": rng.uniform(10, 45),
                               "max_out": rng.uniform(10, 45)}}
    elif kind == "ball":
        group["limits"] = J.ball()
    elif kind == "fixed":
        group["limits"] = J.fixed()
    else:                                   # hinge about a horizontal axis across the chain, half of them limited
        bend = np.radians(rng.uniform(10, 80))
        group["limits"] = J.hinge(-bend, bend) if rng.random() < 0.5 else J.hinge()
        group["twist_axis"], group["up_axis"] = [0, 0, 1.0], [1.0, 0, 0]
    meta = {"kind": f"jointed_{kind}", "count": len(meshes), "joints": [group], "spec": spec}
    return meshes, meta


GENERATORS = (("stack", 0.4, random_stack), ("wall", 0.15, random_wall), ("pile", 0.3, random_pile),
              ("drop", 0.15, random_drop))


def random_world(rng: np.random.Generator, *, stack_max: int = 20, pile_max: int = 30,
                 pile_layers_max: int = 3, constraint_fraction: float = 0.0,
                 joint_fraction: float = 0.0) -> tuple[list[Mesh], dict]:
    """One random scene. The size limits default to the first training runs' (same random stream).
    `constraint_fraction`: share of worlds with constraints (glued slabs 3 : 1 spring rigs).
    `joint_fraction`: share of worlds with joints (`random_jointed`), drawn first."""
    if joint_fraction > 0 and rng.random() < joint_fraction:
        return random_jointed(rng)
    if constraint_fraction > 0 and rng.random() < constraint_fraction:
        return random_glued(rng) if rng.random() < 0.75 else random_springs(rng)
    weights = np.array([w for _, w, _ in GENERATORS])
    name, _, make = GENERATORS[int(rng.choice(len(GENERATORS), p=weights / weights.sum()))]
    if name == "stack":
        return make(rng, max_count=stack_max)
    if name == "pile":
        return make(rng, max_count=pile_max, max_layers=pile_layers_max)
    return make(rng)


def pack_worlds(worlds: list[tuple[list[Mesh], dict]], spacing: float = 2.0) -> tuple[list[Mesh], np.ndarray, list[dict]]:
    """Lay worlds out on a centred square grid in x, z. Returns (meshes, world id per body, metas)."""
    side = math.ceil(math.sqrt(len(worlds)))
    meshes, world, metas = [], [], []
    for w, (parts, meta) in enumerate(worlds):
        gx, gz = divmod(w, side)
        offset = np.array([(gx - (side - 1) / 2) * spacing, 0.0, (gz - (side - 1) / 2) * spacing])
        centre = np.concatenate([v for v, _ in parts]).mean(0) * [1, 0, 1]
        first = len(meshes)
        meshes += [(np.asarray(v) + offset - centre, f) for v, f in parts]
        world += [w] * len(parts)
        metas.append({**meta, "world": w, "bodies": [first, len(meshes)], "shift": offset - centre})
    return meshes, np.asarray(world, np.int64), metas
