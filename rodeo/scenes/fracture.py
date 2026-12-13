"""Phase 3 scenes: pre-fractured, glued objects and spring rigs. Constraints are returned as plain arrays in
`meta` (world-space anchors at the start pose); `make_constraints` turns them into a ConstraintSet."""
from __future__ import annotations

import numpy as np
import trimesh

from .primitives import Mesh, box, refine, transform
from .voronoi import voronoi_fracture


def glued_wall(count=60, extents=(1.2, 0.8, 0.12), gap=0.005, max_edge=0.04, clearance=0.0025, ball_radius=0.1,
               ball_speed=5.0, ball_height=0.45, ball_density=3000.0, density=1000.0, pin_base=True,
               seed=0) -> tuple[list[Mesh], dict]:
    """A Voronoi-fractured slab standing on the ground, glued across every gap, and a ball thrown at it (−z)."""
    chunks, bonds = voronoi_fracture(count, extents, seed, gap)
    lift = np.array([0.0, extents[1] / 2 + clearance, 0.0])
    meshes = [transform(refine(v, f, max_edge), None, lift) for v, f in chunks]
    pins = []
    if pin_base:
        for i, (v, _) in enumerate(meshes):
            low = v[v[:, 1] < clearance + 1e-6]
            if len(low) >= 3:
                pins.append((i, low.mean(0)))
    ball = trimesh.creation.icosphere(subdivisions=2, radius=ball_radius)
    start = [0.0, ball_height, extents[2] / 2 + ball_radius + 0.25]
    meshes.append((np.asarray(ball.vertices) + start, np.asarray(ball.faces)))
    velocity = np.zeros((len(meshes), 3))
    velocity[-1] = [0.0, 0.0, -ball_speed]
    meta = {
        "kind": "glued_wall", "top_body": None, "velocity": velocity,
        "density": [density] * len(chunks) + [ball_density],
        "glue": {"a": [b[0] for b in bonds], "b": [b[1] for b in bonds],
                 "points": np.array([b[2] for b in bonds]) + lift, "area": np.array([b[3] for b in bonds])},
        "pins": {"a": [p[0] for p in pins], "points": np.array([p[1] for p in pins]).reshape(-1, 3)},
    }
    return meshes, meta


def spring_rig(size=0.1, rest=0.2, chain=4, seed=0) -> tuple[list[Mesh], dict]:
    """Three boxes hanging from the world on springs of different rest length, and a chain of boxes joined
    corner to corner by springs, hanging from one world anchor. Nothing touches the ground."""
    cube = box([size] * 3)
    meshes, a, b, pa, pb = [], [], [], [], []
    for i, length in enumerate((0.5 * rest, rest, 1.5 * rest)):
        c = np.array([-0.9 + 0.3 * i, 1.5, 0.0])
        meshes.append(transform(cube, None, c))
        a.append(i), b.append(-1), pa.append(c + [0, size / 2, 0]), pb.append(c + [0, size / 2 + length, 0])
    first = len(meshes)
    for i in range(chain):
        c = np.array([0.3 + i * (size + rest), 2.0, 0.0])
        meshes.append(transform(cube, None, c))
        a.append(first + i)
        pa.append(c + [-size / 2, size / 2, 0])
        if i == 0:
            b.append(-1), pb.append(c + [-size / 2 - rest, size / 2, 0])
        else:
            b.append(first + i - 1), pb.append(c + [-size / 2 - rest, -size / 2, 0])
    meta = {"kind": "spring_rig", "top_body": None,
            "springs": {"a": a, "b": b, "points_a": np.array(pa), "points_b": np.array(pb)}}
    return meshes, meta


def hard_chain(links=6, size=0.1, gap=0.05, height=2.0, seed=0) -> tuple[list[Mesh], dict]:
    """Boxes in a horizontal row, each joined to the one before (the first to the world) by a rod of length
    `gap` between facing face centres. Released, the row swings down as a chain. Nothing touches the ground."""
    cube = box([size] * 3)
    meshes, a, b, pa, pb = [], [], [], [], []
    for i in range(links):
        c = np.array([i * (size + gap), height, 0.0])
        meshes.append(transform(cube, None, c))
        a.append(i), b.append(i - 1)
        pa.append(c + [-size / 2, 0, 0]), pb.append(c + [-size / 2 - gap, 0, 0])
    meta = {"kind": "hard_chain", "top_body": None,
            "hard": {"a": a, "b": b, "points_a": np.array(pa), "points_b": np.array(pb)}}
    return meshes, meta


def soft_beam(links=6, extents=(0.2, 0.05, 0.2), gap=0.005, height=1.0, max_edge=0.05, weight=0.12,
              weight_density=4000.0, weight_drop=0.1, density=1000.0, joint="soft", seed=0) -> tuple[list[Mesh], dict]:
    """A cantilever: flat boxes in a row along x, joined face to face (the first to the world) at the centre
    of each gap by `joint` ("soft" or "hard") constraints, and a heavy box (edge `weight`, 0 for none) dropped on the free end."""
    plank = box(list(extents))
    plank = refine(plank[0], plank[1], max_edge)
    meshes, a, b, pts = [], [], [], []
    for i in range(links):
        c = np.array([i * (extents[0] + gap), height, 0.0])
        meshes.append(transform(plank, None, c))
        a.append(i), b.append(i - 1), pts.append(c + [-(extents[0] + gap) / 2, 0, 0])
    dens = [density] * links
    if weight > 0:
        tip = np.array([(links - 1) * (extents[0] + gap), height + extents[1] / 2 + weight / 2 + weight_drop, 0.0])
        cube = box([weight] * 3)
        meshes.append(transform(refine(cube[0], cube[1], max_edge), None, tip))
        dens.append(weight_density)
    meta = {"kind": "soft_beam", "top_body": None, "density": dens,
            joint: {"a": a, "b": b, "points_a": np.array(pts), "points_b": np.array(pts)}}
    return meshes, meta


COLUMNS = {"stiffness": 0.0, "rest": None, "damping": 0.0, "rot_stiffness": 0.0, "strength": float("inf"),
           "rot_strength": float("inf"), "rot_damping": 0.0, "plastic_threshold": float("inf"), "plastic_rate": 0.0,
           "plastic_hardening": 1.0, "rot_plastic_threshold": float("inf"), "rot_plastic_rate": 0.0,
           "rot_plastic_hardening": 1.0}


def constraint_arrays(meta, spec, *, first_body=0, shift=0.0, bodies=None, dt=None) -> dict:
    """A scene's constraints as plain lists (one entry per constraint), from its `meta` and the constraint
    parameters `spec`. `first_body` and `shift` place the scene inside a packed set of worlds. Hard and soft
    constraints take their stiffness from the masses, so they need `bodies` (the packed set) and, hard, `dt`."""
    inf = float("inf")
    out = {"a": [], "b": [], "points_a": [], "points_b": [], **{key: [] for key in COLUMNS}}

    def add(a, b, pa, pb, **columns):
        n = len(a)
        out["a"] += [int(i) + first_body for i in a]
        out["b"] += [int(i) + first_body if i >= 0 else -1 for i in b]
        out["points_a"] += [np.asarray(x) + shift for x in pa]
        out["points_b"] += [np.asarray(x) + shift for x in pb]
        for key, default in COLUMNS.items():
            value = columns.get(key, default)
            out[key] += list(value) if isinstance(value, (list, np.ndarray)) else [value] * n

    if "glue" in meta:
        g, p = meta["glue"], {k: float(v) for k, v in spec["glue"].items()}
        area = np.asarray(g["area"])
        for body_b, group, areas in ((g["b"], g, area), ([-1] * len(meta["pins"]["a"]), meta["pins"], None)):
            n = len(group["a"])
            ar = areas if areas is not None else np.full(n, float(np.median(area)))
            r2 = ar / np.pi
            strength = p.get("strength_per_area", inf) * ar * (p.get("pin_strength_factor", inf) if areas is None else 1.0)
            add(group["a"], body_b, group["points"], group["points"], stiffness=p["stiffness_per_area"] * ar,
                rest=0.0, damping=p.get("damping", 0.0),
                rot_stiffness=p["stiffness_per_area"] * ar * r2 / 4,   # bending stiffness of a disc of springs
                strength=strength, rot_strength=strength * np.sqrt(r2) / 2)
    if "springs" in meta:
        g, p = meta["springs"], {k: float(v) for k, v in spec["spring"].items()}
        add(g["a"], g["b"], g["points_a"], g["points_b"], stiffness=p["stiffness"], damping=p.get("damping", 0.0))
    if "hard" in meta or "soft" in meta:
        from ..constraints import types
        mass, inertia = types.mass_and_inertia(bodies)
        ids = lambda x: [int(i) + first_body if i >= 0 else -1 for i in x]  # noqa: E731
    if "hard" in meta:
        g, p = meta["hard"], dict(spec["hard"])
        add(g["a"], g["b"], g["points_a"], g["points_b"],
            **types.hard(mass, inertia, ids(g["a"]), ids(g["b"]), dt, kind=p.get("kind", "all"),
                         factor=float(p.get("factor", 1.0e3))))
    if "soft" in meta:
        g, p = meta["soft"], dict(spec["soft"])
        flow, turn = p.pop("plasticity", None) or {}, p.pop("angular_plasticity", None) or {}
        columns = types.soft(mass, inertia, ids(g["a"]), ids(g["b"]), **p)
        if flow:
            columns.update(plastic_threshold=float(flow["threshold"]), plastic_rate=float(flow["rate"]),
                           plastic_hardening=float(flow.get("hardening", 1.0)))
        if turn:
            columns.update(rot_plastic_threshold=float(np.radians(turn["threshold_degrees"])),
                           rot_plastic_rate=float(turn["rate"]), rot_plastic_hardening=float(turn.get("hardening", 1.0)))
        add(g["a"], g["b"], g["points_a"], g["points_b"], **columns)
    out["rest"] = [float(np.linalg.norm(np.asarray(x) - np.asarray(y))) if r is None else r
                   for r, x, y in zip(out["rest"], out["points_a"], out["points_b"])]
    return out


def build_constraints(q0, arrays: list[dict]):
    """One ConstraintSet from the arrays of one or more scenes (None when there is no constraint)."""
    import torch

    from ..constraints.anchor import ConstraintSet
    joined = {key: [x for part in arrays for x in part[key]] for key in arrays[0]} if arrays else {"a": []}
    if not joined["a"]:
        return None
    t = lambda key: torch.tensor(np.asarray(joined[key], dtype=np.float64))  # noqa: E731
    return ConstraintSet.build(q0, joined["a"], joined["b"], np.array(joined["points_a"]), np.array(joined["points_b"]),
                               rest_length=t("rest"), **{key: t(key) for key in COLUMNS if key != "rest"})


def make_constraints(q0, meta, spec, bodies=None, dt=None):
    """ConstraintSet from a scene's `meta` and the config's constraint parameters (`spec`)."""
    return build_constraints(q0, [constraint_arrays(meta, spec, bodies=bodies, dt=dt)])
