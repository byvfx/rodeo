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


def constraint_arrays(meta, spec, *, first_body=0, shift=0.0) -> dict:
    """A scene's constraints as plain lists (one entry per constraint), from its `meta` and the constraint
    parameters `spec`. `first_body` and `shift` place the scene inside a packed set of worlds."""
    inf = float("inf")
    a, b, pa, pb, k, rest, c, kr, s, sr = ([] for _ in range(10))
    if "glue" in meta:
        g, p = meta["glue"], {k: float(v) for k, v in spec["glue"].items()}
        area = np.asarray(g["area"])
        for body_b, group, areas in ((g["b"], g, area), ([-1] * len(meta["pins"]["a"]), meta["pins"], None)):
            n = len(group["a"])
            ar = areas if areas is not None else np.full(n, float(np.median(area)))
            r2 = ar / np.pi
            a += list(group["a"]); b += list(body_b); pa += list(group["points"]); pb += list(group["points"])
            k += list(p["stiffness_per_area"] * ar); rest += [0.0] * n; c += [p.get("damping", 0.0)] * n
            kr += list(p["stiffness_per_area"] * ar * r2 / 4)   # bending stiffness of a disc of springs
            strength = p.get("strength_per_area", inf) * ar * (p.get("pin_strength_factor", inf) if areas is None else 1.0)
            s += list(strength); sr += list(strength * np.sqrt(r2) / 2)
    if "springs" in meta:
        g, p = meta["springs"], {k: float(v) for k, v in spec["spring"].items()}
        n = len(g["a"])
        a += list(g["a"]); b += list(g["b"]); pa += list(g["points_a"]); pb += list(g["points_b"])
        k += [p["stiffness"]] * n; rest += [None] * n; c += [p.get("damping", 0.0)] * n
        kr += [0.0] * n; s += [inf] * n; sr += [inf] * n
    rest = [float(np.linalg.norm(np.asarray(x) - np.asarray(y))) if r is None else r for r, x, y in zip(rest, pa, pb)]
    return {"a": [int(i) + first_body for i in a], "b": [int(i) + first_body if i >= 0 else -1 for i in b],
            "points_a": [np.asarray(x) + shift for x in pa], "points_b": [np.asarray(x) + shift for x in pb],
            "stiffness": k, "rest": rest, "damping": c, "rot_stiffness": kr, "strength": s, "rot_strength": sr}


def build_constraints(q0, arrays: list[dict]):
    """One ConstraintSet from the arrays of one or more scenes (None when there is no constraint)."""
    import torch

    from ..constraints.anchor import ConstraintSet
    joined = {key: [x for part in arrays for x in part[key]] for key in arrays[0]} if arrays else {"a": []}
    if not joined["a"]:
        return None
    t = lambda key: torch.tensor(np.asarray(joined[key], dtype=np.float64))  # noqa: E731
    return ConstraintSet.build(q0, joined["a"], joined["b"], np.array(joined["points_a"]), np.array(joined["points_b"]),
                               stiffness=t("stiffness"), rest_length=t("rest"), damping=t("damping"),
                               rot_stiffness=t("rot_stiffness"), strength=t("strength"), rot_strength=t("rot_strength"))


def make_constraints(q0, meta, spec):
    """ConstraintSet from a scene's `meta` and the config's constraint parameters (`spec`)."""
    return build_constraints(q0, [constraint_arrays(meta, spec)])
