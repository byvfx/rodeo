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
           "rot_plastic_hardening": 1.0, "impact_strength": float("inf"), "half_life": float("inf"),
           "propagation_rate": 0.0}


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
            blow = p.get("impact_strength_per_area", inf) * ar * (p.get("pin_strength_factor", inf) if areas is None else 1.0)
            add(group["a"], body_b, group["points"], group["points"], stiffness=p["stiffness_per_area"] * ar,
                rest=0.0, damping=p.get("damping", 0.0),
                rot_stiffness=p["stiffness_per_area"] * ar * r2 / 4,   # bending stiffness of a disc of springs
                strength=strength, rot_strength=strength * np.sqrt(r2) / 2, impact_strength=blow,
                half_life=p.get("half_life", inf), propagation_rate=p.get("propagation_rate", 0.0))
    if "springs" in meta:
        g, p = meta["springs"], {k: float(v) for k, v in spec["spring"].items()}
        add(g["a"], g["b"], g["points_a"], g["points_b"], stiffness=p["stiffness"], damping=p.get("damping", 0.0),
            strength=p.get("strength", inf))
    if "hard" in meta or "soft" in meta:
        from ..constraints import types
        mass, inertia = types.mass_and_inertia(bodies)
        ids = lambda x: [int(i) + first_body if i >= 0 else -1 for i in x]  # noqa: E731
    if "hard" in meta:
        g, p = meta["hard"], dict(spec["hard"])
        add(g["a"], g["b"], g["points_a"], g["points_b"],
            **types.hard(mass, inertia, ids(g["a"]), ids(g["b"]), dt, kind=p.get("kind", "all"),
                         factor=float(p.get("factor", 1.0e3))),
            strength=float(p.get("strength", inf)), rot_strength=float(p.get("rot_strength", inf)))
    if "soft" in meta:
        g, p = meta["soft"], dict(spec["soft"])
        flow, turn = p.pop("plasticity", None) or {}, p.pop("angular_plasticity", None) or {}
        breaking = {key: float(p.pop(key, inf)) for key in ("strength", "rot_strength")}
        columns = types.soft(mass, inertia, ids(g["a"]), ids(g["b"]), **p)
        columns.update(breaking)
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
    """ConstraintSet from a scene's `meta` and the config's constraint parameters (`spec`). Glue takes, beside
    stiffness and strength per area, the impact rule of `anchor`: `impact_strength_per_area` [N·s/m²], `half_life`
    [s], `propagation_rate`, `propagation_iterations`, and `track_impact` (measure it without a strength)."""
    cs = build_constraints(q0, [constraint_arrays(meta, spec, bodies=bodies, dt=dt)])
    glue = spec.get("glue") or {}
    if cs is not None:
        cs.propagation_iterations = int(glue.get("propagation_iterations", 0))
        cs.track_impact = bool(glue.get("track_impact", False))
    return cs


def rammed_wall(speed=2.0, animated_steps=80, max_force=1500.0, weight=10.0, **kw) -> tuple[list[Mesh], dict]:
    """The glued wall with its ball animated: it moves at `speed` along −z for `animated_steps` steps, pushing with
    at most `max_force` [N], and is then released."""
    meshes, meta = glued_wall(ball_speed=0.0, **kw)
    meta["kind"] = "rammed_wall"
    meta["animation"] = [{"body": len(meshes) - 1, "velocity": [0.0, 0.0, -float(speed)], "steps": int(animated_steps),
                          "max_force": float(max_force), "weight": float(weight)}]
    return meshes, meta


def make_animation(q0, meta, bodies, dt, weight=1.0e4):
    """`AnimationSet` from a scene's `meta["animation"]` (None without any): each entry moves one body at a
    constant `velocity` for `steps` steps, with at most `max_force` (default: no limit), and then releases it."""
    import torch

    from ..constraints.animation import AnimationSet, rigid_path
    entries = meta.get("animation")
    if not entries:
        return None
    total = max(int(e["steps"]) for e in entries)
    t = torch.arange(1, total + 1, dtype=q0.dtype, device=q0.device)[:, None] * dt
    eye = torch.eye(3, dtype=q0.dtype, device=q0.device).expand(total, 3, 3)
    poses = [rigid_path(q0[int(e["body"])], eye, t.clamp(max=int(e["steps"]) * dt)
                        * torch.as_tensor(e["velocity"], dtype=q0.dtype, device=q0.device)) for e in entries]
    return AnimationSet.build(bodies, [int(e["body"]) for e in entries], torch.stack(poses, 1),
                              weight=[float(e.get("weight", weight)) for e in entries],
                              release=[int(e["steps"]) for e in entries],
                              max_force=[float(e.get("max_force", np.inf)) for e in entries])


# ---------------------------------------------------------------------------------------------- joints


def cone_chain(links=8, extents=(0.2, 0.05, 0.05), gap=0.01, height=2.0, seed=0) -> tuple[list[Mesh], dict]:
    """Bars in a horizontal row along x, each joined to the one before (the first to the world) by a cone
    twist joint at the centre of the gap, twist axis along the bar. Released, the row swings down and each
    joint bends as far as its cone lets it. Nothing touches the ground."""
    bar = box(list(extents))
    meshes, a, b, pts = [], [], [], []
    for i in range(links):
        c = np.array([i * (extents[0] + gap), height, 0.0])
        meshes.append(transform(bar, None, c))
        a.append(i), b.append(i - 1), pts.append(c + [-(extents[0] + gap) / 2, 0, 0])
    meta = {"kind": "cone_chain", "top_body": None,
            "joints": [{"kind": "cone_twist", "a": a, "b": b, "points": np.array(pts),
                        "twist_axis": [1.0, 0, 0], "up_axis": [0, 1.0, 0]}]}
    return meshes, meta


def slider_rig(size=0.1, seed=0) -> tuple[list[Mesh], dict]:
    """Four boxes on sliders. 0: a rail sloping 30° down, 0.6 m long. 1: a horizontal rail, pushed at 2 m/s
    into its end stop. 2: a horizontal rail through a point beside the box, so the box swings about the rail
    up to its maximum rotation (45°) while it slides. 3: a box sliding on box 0 (body to body), across the slope."""
    cube = box([size] * 3)
    s, c = np.sin(np.radians(30)), np.cos(np.radians(30))
    centres = np.array([[-1.0, 1.5, 0.0], [0.0, 1.5, 0.0], [0.6, 1.5, 0.0], [-1.0, 1.5 + size + 0.01, 0.0]])
    meshes = [transform(cube, None, x) for x in centres]
    velocity = np.zeros((4, 3))
    velocity[1] = [2.0, 0.0, 0.0]
    velocity[2] = [0.5, 0.0, 0.0]
    velocity[3] = [0.0, 0.0, 1.0]
    meta = {"kind": "slider_rig", "top_body": None, "velocity": velocity,
            "joints": [{"kind": "slider", "a": [0, 1, 2, 3], "b": [-1, -1, -1, 0],
                        "points": centres + [[0, 0, 0], [0, 0, 0], [0, 0, 0.15], [0, 0, 0]],
                        "twist_axis": [[c, -s, 0], [1.0, 0, 0], [1.0, 0, 0], [0, 0, 1.0]],
                        "up_axis": [[s, c, 0], [0, 1.0, 0], [0, 1.0, 0], [0, 1.0, 0]],
                        "slide_range": [[0.0, 0.6], [-0.3, 0.3], [-0.3, 0.3], [-0.2, 0.2]],
                        "max_rotation": [0.0, 0.0, 45.0, 0.0]}]}
    return meshes, meta


SIX_AXIS = ("ball", "hinge", "fixed", "universal", "hinge2", "six_dof")


def joint_gallery(size=0.1, spacing=0.7, height=1.5, seed=0) -> tuple[list[Mesh], dict]:
    """One mechanism per six-axis preset, each on the world, in a row along x; nothing touches anything.
    0 ball: a box swinging round on an arm. 1 hinge with a limit: an arm that falls to −60° and stops.
    2 hinge with a motor: a bar turning at 3 rad/s. 3 fixed: a box held beside its anchor. 4 universal: a
    pendulum that swings both ways but cannot turn about the vertical. 5 hinge2: a wheel on a suspension
    spring, driven at 8 rad/s, thrown into a steering turn that ±20° stops. 6 six-axis with springs: a box
    bobbing on a vertical spring (2 Hz) and twisting on a torsion spring (1 Hz)."""
    from ..constraints import joint as J
    inf = float("inf")
    cube, bar = box([size] * 3), box([3 * size, size / 2, size / 2])
    anchor = np.array([[i * spacing, height, 0.0] for i in range(7)])
    offset = np.array([[0.2, 0, 0], [0.2, 0, 0], [0, 0, 0], [0.2, 0, 0], [0, -0.25, 0], [0, 0, 0], [0, 0, 0]])
    meshes = [transform(bar if i == 2 else cube, None, anchor[i] + offset[i]) for i in range(7)]
    velocity, spin = np.zeros((7, 3)), np.zeros((7, 3))
    velocity[0], velocity[4] = [0, 0, 1.0], [0.8, 0, 0.5]
    spin[5], spin[6] = [0, 3.0, 0], [0, 2.0, 0]
    x, y, z = [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]

    def group(kind, i, limits, twist, up, **extra):
        return {"kind": kind, "a": [i], "b": [-1], "points": anchor[[i]], "twist_axis": twist, "up_axis": up,
                "limits": limits, **extra}

    joints = [group("ball", 0, J.ball(), x, y),
              group("hinge", 1, J.hinge(-np.radians(60), np.radians(10)), z, x),
              group("hinge", 2, J.hinge(), z, x, motors={3: {"velocity": 3.0}}),
              group("fixed", 3, J.fixed(), x, y),
              group("universal", 4, J.universal(), x, [0, -1.0, 0]),          # z (in the body) is horizontal too
              group("hinge2", 5, J.hinge2((-np.radians(20), np.radians(20)), (-0.2, 0.2)), [0, -1.0, 0], x,
                    springs={0: {"frequency": 3.0, "damping_ratio": 0.3}}, motors={5: {"velocity": 8.0}}),
              group("six_dof", 6, J.six_dof(((0, 0), (-inf, inf), (0, 0)), ((0, 0), (-inf, inf), (0, 0))), x, y,
                    springs={1: {"frequency": 2.0}, 4: {"frequency": 1.0}})]
    return meshes, {"kind": "joint_gallery", "top_body": None, "velocity": velocity, "spin": spin, "joints": joints}


def no_collide(meta, spec):
    """Body pairs of the joints whose config says `collide: false`: the two bodies of such a joint do not
    collide with each other (Bullet's "disable collisions between linked bodies")."""
    return [(a, b) for g in meta.get("joints", []) if spec.get(g["kind"], spec.get("six_axis", {})).get("collide", True) is False
            for a, b in zip(g["a"], g["b"]) if min(a, b) >= 0]


def make_joints(q0, meta, spec, bodies, dt):
    """JointSet from a scene's `meta["joints"]` groups and the config's parameters, or None without joints.
    `spec[kind]`: limits in degrees (cone twist: max_twist, max_up, max_out; null = free), the stiffness
    options of `types.joint`, and for a cone twist `motor: {frequency, damping_ratio, follow}`. A slider's
    range and maximum rotation come with the scene (per joint)."""
    import torch

    from ..constraints import joint, types
    groups = meta.get("joints", [])
    if not groups:
        return None
    mass, inertia = types.mass_and_inertia(bodies)
    cols = {}

    def put(key, values, n, shape=()):
        cols.setdefault(key, []).append(np.broadcast_to(np.asarray(values, dtype=np.float64), (n, *shape)).copy())

    for g in groups:
        p = dict(spec.get(g["kind"], spec.get("six_axis", {}) if g["kind"] in SIX_AXIS else {}))
        n, a, b = len(g["a"]), list(g["a"]), list(g["b"])
        motor = p.pop("motor", None) or {}
        put("strength", float(p.pop("strength", np.inf)), n), put("rot_strength", float(p.pop("rot_strength", np.inf)), n)
        p.pop("collide", None)          # see `no_collide`
        if g["kind"] == "cone_twist":
            lim = joint.cone_twist(*(joint.degrees(p.pop(key, None)) for key in ("max_twist", "max_up", "max_out")))
            lim = {key: np.broadcast_to(np.asarray(v), (n, *np.shape(v))) for key, v in lim.items()}
        elif g["kind"] == "slider":
            ranges = np.broadcast_to(np.asarray(g["slide_range"], dtype=np.float64), (n, 2))
            turns = np.broadcast_to(np.asarray(g["max_rotation"], dtype=np.float64), (n,))
            each = [joint.slider(r, np.radians(t)) for r, t in zip(ranges, turns)]
            lim = {key: np.array([x[key] for x in each]) for key in each[0]}
        elif g["kind"] in SIX_AXIS:          # limits come with the scene (`joint.six_dof` and its presets)
            lim = {key: np.broadcast_to(np.asarray(v, dtype=np.float64), (n, 3)) for key, v in g["limits"].items()}
        else:
            raise ValueError(f"joint kind {g['kind']!r}")
        six = g["kind"] in SIX_AXIS
        put("ang_lo", lim["ang_lo"] if six else np.nan, n, (3,)), put("ang_hi", lim["ang_hi"] if six else np.nan, n, (3,))
        for key, v in types.axes(mass, inertia, a, b, dt, springs=g.get("springs"), motors=g.get("motors")).items():
            put(key, v, n, (6,))
        put("a", a, n), put("b", b, n), put("points", g["points"], n, (3,))
        put("twist_axis", g["twist_axis"], n, (3,)), put("up_axis", g["up_axis"], n, (3,))
        put("lin_lo", lim["lin_lo"], n, (3,)), put("lin_hi", lim["lin_hi"], n, (3,))
        put("cone", np.inf if six else lim["cone"], n, (2,)), put("twist", np.inf if six else lim["twist"], n)
        for key, v in types.joint(mass, inertia, a, b, dt, **{k: float(x) for k, x in p.items()}).items():
            put(key, v, n)
        follow = bool(motor.pop("follow", False))
        drive = (types.motor(inertia, a, b, **{k: float(x) for k, x in motor.items()}) if motor
                 else {"motor_stiffness": 0.0, "motor_damping": 0.0})
        put("motor_stiffness", drive["motor_stiffness"], n), put("motor_damping", drive["motor_damping"], n)
        put("motor_follow", follow, n)
    c = {key: np.concatenate(v) for key, v in cols.items()}
    return joint.JointSet.build(q0, c.pop("a").astype(np.int64), c.pop("b").astype(np.int64), c.pop("points"),
                                motor_follow=torch.as_tensor(c.pop("motor_follow") > 0), **c)


def gear_train(seed=0) -> tuple[list[Mesh], dict]:
    """Three wheels (flat boxes) on hinges to the world, not touching. 0: large, driven at 3 rad/s about z.
    1: half the size, geared to 0 (ratio 0.5): it turns the other way twice as fast. 2: about the y axis,
    geared to 1 round the corner (ratio −1): the same speed about its own axis."""
    from ..constraints import joint as J
    x, y, z = [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]
    centres = np.array([[0.0, 1.5, 0.0], [0.45, 1.5, 0.0], [0.8, 1.5, 0.0]])
    meshes = [transform(box([0.3, 0.3, 0.05]), None, centres[0]), transform(box([0.15, 0.15, 0.05]), None, centres[1]),
              transform(box([0.15, 0.05, 0.15]), None, centres[2])]
    hinges = [{"kind": "hinge", "a": [i], "b": [-1], "points": centres[[i]], "twist_axis": axis, "up_axis": x,
               "limits": J.hinge(), **extra}
              for i, (axis, extra) in enumerate([(z, {"motors": {3: {"velocity": 3.0}}}), (z, {}), (y, {})])]
    gears = [{"a": [0, 1], "b": [1, 2], "axis_a": [z, z], "axis_b": [z, y], "ratio": [0.5, -1.0]}]
    return meshes, {"kind": "gear_train", "top_body": None, "joints": hinges, "gears": gears}


def make_gears(q0, meta, spec, bodies, dt):
    """GearSet from a scene's `meta["gears"]` groups, or None. `spec["gear"]`: `factor` (stiffness, see
    `types.gear`) and `hold` (carry the mismatch between steps; default true)."""
    from ..constraints import types
    from ..constraints.gear import GearSet
    groups = meta.get("gears", [])
    if not groups:
        return None
    p = dict(spec.get("gear", {}))
    hold, strength = bool(p.pop("hold", True)), float(p.pop("strength", np.inf))
    _, inertia = types.mass_and_inertia(bodies)
    a = np.concatenate([np.asarray(g["a"], np.int64) for g in groups])
    b = np.concatenate([np.asarray(g["b"], np.int64) for g in groups])
    stack = lambda key, *shape: np.concatenate([np.broadcast_to(np.asarray(g[key], np.float64), (len(g["a"]), *shape))  # noqa: E731
                                                for g in groups])
    return GearSet.build(q0, a, b, stack("axis_a", 3), stack("axis_b", 3), ratio=stack("ratio"), hold=hold, strength=strength,
                         **types.gear(inertia, a, b, dt, **{k: float(v) for k, v in p.items()}))


# ---------------------------------------------------------------------------------------------- switching


def breaking_beam(links=6, weight=0.12, **kw) -> tuple[list[Mesh], dict]:
    """The cantilever of `soft_beam` with hard joints, and behind each of them a cone twist joint (twist axis
    along the beam) that takes over when the hard joint breaks: the beam bends where it broke instead of
    coming apart. Whether anything breaks, and whether the cone twist joints break in turn, is set by the
    strengths in the config."""
    meshes, meta = soft_beam(links=links, weight=weight, joint="hard", **kw)
    g = meta["hard"]
    meta["kind"] = "breaking_beam"
    meta["joints"] = [{"kind": "cone_twist", "a": g["a"], "b": g["b"], "points": g["points_a"],
                       "twist_axis": [1.0, 0, 0], "up_axis": [0, 1.0, 0]}]
    meta["switches"] = [{"from": "hard", "to": 0}]         # constraint group → joint group, one to one
    return meshes, meta


def make_switches(meta, constraints, joints):
    """`Switches` from a scene's `meta["switches"]` (None without any): each entry links the constraints of an
    anchor group ("glue", "pins", "springs", "hard", "soft") to the joints of joint group number `to`."""
    from ..constraints.switch import Switches
    entries = meta.get("switches", [])
    if not entries:
        return None
    sizes = {"glue": len(meta["glue"]["a"]) if "glue" in meta else 0,
             "pins": len(meta["pins"]["a"]) if "glue" in meta else 0,
             **{key: len(meta[key]["a"]) if key in meta else 0 for key in ("springs", "hard", "soft")}}
    first, n = {}, 0
    for key in ("glue", "pins", "springs", "hard", "soft"):     # the order of `constraint_arrays`
        first[key], n = n, n + sizes[key]
    joint_first = np.cumsum([0] + [len(g["a"]) for g in meta.get("joints", [])])
    out = Switches()
    for e in entries:
        count = sizes[e["from"]]
        out.link(constraints, np.arange(first[e["from"]], first[e["from"]] + count),
                 joints, np.arange(joint_first[e["to"]], joint_first[e["to"]] + count))
    return out


# ---------------------------------------------------------------------------------------------- handoff tests


def glued_glass(segments=10, rows=4, radius=0.12, height=0.32, wall=0.025, gap=0.005, max_edge=0.04, drop=0.05,
                speed=3.0, tilt_degrees=25.0, density=2500.0, seed=0) -> tuple[list[Mesh], dict]:
    """A drinking glass (large: `radius` to the outside of the wall), pre-fractured into `rows` rings of
    `segments` wall pieces and `segments` wedges of the base, glued across every gap, tilted and moving down at
    `speed` with its lowest point `drop` above the floor. Every piece is convex."""
    from .primitives import convex_hull
    step = 2 * np.pi / segments
    inner = radius - wall
    row = (height - wall) / rows

    def sector(r0, r1, k, y0, y1):
        """Piece between radii r0, r1, angles k·step and (k+1)·step, heights y0, y1, pulled back gap/2."""
        pts = []
        for r in (r0 + gap / 2, r1):
            trim = gap / 2 / r
            for t in (k * step + trim, (k + 0.5) * step, (k + 1) * step - trim):
                pts += [[r * np.cos(t), y, r * np.sin(t)] for y in (y0 + gap / 2, y1 - gap / 2)]
        return convex_hull(np.array(pts), max_edge)

    polar = lambda r, t, y: np.array([r * np.cos(t), y, r * np.sin(t)])   # noqa: E731
    meshes, bonds = [], []
    hole = 0.15 * radius                                       # the base's wedges stop short of the centre
    base = lambda k: k % segments                              # noqa: E731
    piece = lambda j, k: segments * (1 + j) + k % segments     # noqa: E731
    for k in range(segments):
        meshes.append(sector(hole, radius, k, -gap / 2, wall))
        bonds.append((base(k), base(k + 1), polar((hole + radius) / 2, (k + 1) * step, wall / 2), (radius - hole) * wall))
    mid = (inner + radius) / 2
    for j in range(rows):
        y0, y1 = wall + j * row, wall + (j + 1) * row
        for k in range(segments):
            meshes.append(sector(inner, radius, k, y0, y1))
            bonds.append((piece(j, k), piece(j, k + 1), polar(mid, (k + 1) * step, (y0 + y1) / 2), wall * row))
            below = base(k) if j == 0 else piece(j - 1, k)
            bonds.append((below, piece(j, k), polar(mid, (k + 0.5) * step, y0), wall * mid * step))
    t = np.radians(tilt_degrees)
    turn = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])
    meshes = [transform(m, turn) for m in meshes]
    lift = np.array([0.0, drop - min(float(v[:, 1].min()) for v, _ in meshes), 0.0])
    meshes = [transform(m, None, lift) for m in meshes]
    velocity = np.zeros((len(meshes), 3))
    velocity[:, 1] = -speed
    meta = {"kind": "glued_glass", "top_body": None, "velocity": velocity, "density": [density] * len(meshes),
            "glue": {"a": [b[0] for b in bonds], "b": [b[1] for b in bonds],
                     "points": np.array([b[2] for b in bonds]) @ turn.T + lift, "area": np.array([b[3] for b in bonds])},
            "pins": {"a": [], "points": np.zeros((0, 3))}}
    return meshes, meta


def loaded_slab(count=40, extents=(1.2, 0.1, 0.5), gap=0.005, max_edge=0.05, support=0.12, support_height=0.3,
                weight=(0.25, 0.25, 0.25), weight_density=8000.0, weight_drop=0.01, density=2300.0,
                clearance=0.004, seed=0) -> tuple[list[Mesh], dict]:
    """A Voronoi-fractured slab lying across two fixed supports at its ends, glued across every gap, with a
    heavy box set down on its middle from `weight_drop` above it."""
    chunks, bonds = voronoi_fracture(count, extents, seed, gap)
    top = support_height + clearance + extents[1]
    lift = np.array([0.0, top - extents[1] / 2, 0.0])
    meshes = [transform(refine(v, f, max_edge), None, lift) for v, f in chunks]
    for side in (-1.0, 1.0):
        block = box([support, support_height, extents[2]])
        meshes.append(transform(refine(block[0], block[1], max_edge), None,
                                [side * (extents[0] - support) / 2, support_height / 2, 0.0]))
    block = box(list(weight))
    meshes.append(transform(refine(block[0], block[1], max_edge), None,
                            [0.0, top + clearance + weight_drop + weight[1] / 2, 0.0]))
    static = np.zeros(len(meshes), bool)
    static[len(chunks):len(chunks) + 2] = True
    meta = {"kind": "loaded_slab", "top_body": None, "static": static,
            "density": [density] * len(chunks) + [density, density, weight_density],
            "glue": {"a": [b[0] for b in bonds], "b": [b[1] for b in bonds],
                     "points": np.array([b[2] for b in bonds]) + lift, "area": np.array([b[3] for b in bonds])},
            "pins": {"a": [], "points": np.zeros((0, 3))}}
    return meshes, meta
