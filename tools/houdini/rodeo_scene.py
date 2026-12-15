"""RODEO bridge, Houdini side: write a scene file from packed pieces and a constraint network, and run the solver.

Runs in Houdini's Python (needs only `hou` and numpy). The file format is described in rodeo/io/scene.py.

    import rodeo_scene
    rodeo_scene.export(pieces_geo, constraints_geo, "scene.npz", fps=hou.fps())
    rodeo_scene.solve("scene.npz", "rollout.npz", frames=48)       # runs the solver in WSL
    # then a Python SOP with rodeo_apply.py on the same packed pieces, `npz` = rollout.npz

Pieces: one packed primitive per piece (Assemble with Create Packed Geometry, or Pack by name) carrying `name`;
optional point attributes `active` (0: does not move), `v`, `w` (initial velocities), `density` (kg/m³).
Unpacked polygons with a primitive `name` work too. Pieces must be closed and in their rest pose.
Constraints: two-point polylines whose points carry the `name` of the piece they hold (empty: the world);
primitive attributes `constraint_name` (only Glue is read so far), `strength` (a multiplier, negative =
unbreakable) and `area` are optional; primitives in the `broken` group are left out.
"""
import json
import subprocess
from pathlib import Path

import hou
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
KEYS = ("names", "points", "triangles", "point_piece", "active", "density", "v", "w",
        "c_a", "c_b", "c_point", "c_name", "c_strength", "c_area", "fps")


def _verb(name, geo, **parms):
    verb = hou.sopNodeTypeCategory().nodeVerb(name)
    verb.setParms(parms)
    out = hou.Geometry()
    verb.execute(out, [geo])
    return out


def _resolved_names(geo):
    """(writable copy with a primitive `name` on every packed primitive, {name: point number}): Assemble names the
    packed points, Pack by name the primitives; either is taken."""
    prim = list(geo.primStringAttribValues("name")) if geo.findPrimAttrib("name") is not None else [""] * len(geo.prims())
    point = geo.pointStringAttribValues("name") if geo.findPointAttrib("name") is not None else None
    holder = {}
    for k, p in enumerate(geo.prims()):
        if not isinstance(p, hou.PackedPrim):
            continue
        number = p.vertex(0).point().number()
        if not prim[k] and point is not None:
            prim[k] = point[number]
        if not prim[k]:
            raise hou.NodeError("packed primitive %d has no `name`" % k)
        holder[prim[k]] = number
    copy = hou.Geometry(geo)
    if copy.findPrimAttrib("name") is None:
        copy.addAttrib(hou.attribType.Prim, "name", "")
    copy.setPrimStringAttribValues("name", tuple(prim))
    return copy, holder


def _piece_attrib(geo, holder, attr, names, default, size):
    """Per-piece values of a point attribute of the packed pieces (`holder`: each piece's packed point)."""
    out = np.tile(np.asarray(default, np.float64), (len(names), 1)) if size > 1 else np.full(len(names), float(default))
    if geo.findPointAttrib(attr) is not None and holder:
        data = np.array(geo.pointFloatAttribValues(attr), np.float64)
        data = data.reshape(-1, size) if size > 1 else data
        for i, n in enumerate(names):
            if n in holder:
                out[i] = data[holder[n]]
    return out


def gather_pieces(geo, density=1000.0):
    """names, points, triangles, point_piece, active, density, v, w from the pieces geometry."""
    flat, holder = geo, {}
    if any(isinstance(p, hou.PackedPrim) for p in geo.prims()):
        named, holder = _resolved_names(geo)
        flat = _verb("unpack", named, transfer_attributes="name")
    if flat.findPrimAttrib("name") is None:
        raise hou.NodeError("the pieces need a `name` attribute (one name per piece)")
    flat = _verb("divide", flat, convex=1, usemaxsides=1, numsides=3)                                   # triangles
    # (the order of a vertex attribute's values is not primitive by primitive, so the corners are read one by one)
    corners = [[v.point().number() for v in p.vertices()] for p in flat.prims()]
    if any(len(c) != 3 for c in corners) or any(p.type() != hou.primType.Polygon for p in flat.prims()):
        raise hou.NodeError("the pieces must be closed polygon meshes (no curves, volumes or open primitives)")
    tri = np.array(corners, np.int64).reshape(-1, 3)
    pos = np.array(flat.pointFloatAttribValues("P"), np.float64).reshape(-1, 3)
    prim_names = np.array(flat.primStringAttribValues("name"))
    names = list(dict.fromkeys(prim_names.tolist()))               # in order of first appearance
    index = {n: i for i, n in enumerate(names)}
    tri_piece = np.array([index[n] for n in prim_names], np.int64)
    points, triangles, point_piece, offset = [], [], [], 0
    for b in range(len(names)):
        t = tri[tri_piece == b]
        ids, local = np.unique(t, return_inverse=True)
        p, t = pos[ids], local.reshape(-1, 3)
        a, c, d = p[t[:, 0]] - p.mean(0), p[t[:, 1]] - p.mean(0), p[t[:, 2]] - p.mean(0)
        if np.einsum("ij,ij->i", a, np.cross(c, d)).sum() < 0:     # Houdini winds polygons the other way
            t = t[:, ::-1]
        points.append(p), triangles.append(t + offset), point_piece.append(np.full(len(p), b))
        offset += len(p)
    dens = _piece_attrib(geo, holder, "density", names, density, 1)
    return {"names": np.array(names), "points": np.concatenate(points), "triangles": np.concatenate(triangles),
            "point_piece": np.concatenate(point_piece),
            "active": _piece_attrib(geo, holder, "active", names, 1, 1).astype(np.int64),
            "density": np.where(dens > 0, dens, density),    # a merge fills missing values with 0
            "v": _piece_attrib(geo, holder, "v", names, (0, 0, 0), 3), "w": _piece_attrib(geo, holder, "w", names, (0, 0, 0), 3)}


def gather_constraints(geo, names):
    """c_a, c_b, c_point, c_name, c_strength, c_area from the constraint network (geo may be None)."""
    a, b, point, kind, strength, area = [], [], [], [], [], []
    skipped = 0
    if geo is not None and len(geo.prims()):
        if geo.findPointAttrib("name") is None:
            raise hou.NodeError("the constraint points need a `name` attribute (the piece each one holds)")
        index = {n: i for i, n in enumerate(names)}
        point_names = geo.pointStringAttribValues("name")
        pos = np.array(geo.pointFloatAttribValues("P"), np.float64).reshape(-1, 3)
        broken = geo.findPrimGroup("broken")
        gone = {p.number() for p in broken.prims()} if broken is not None else set()
        has = lambda n: geo.findPrimAttrib(n) is not None  # noqa: E731
        kinds = geo.primStringAttribValues("constraint_name") if has("constraint_name") else None
        strengths = geo.primFloatAttribValues("strength") if has("strength") else None
        areas = geo.primFloatAttribValues("area") if has("area") else None
        for prim in geo.prims():
            k = prim.number()
            ends = [v.point().number() for v in prim.vertices()]
            if k in gone or len(ends) != 2:
                skipped += k not in gone
                continue
            i, j = (index.get(point_names[e], -1) if point_names[e] else -1 for e in ends)
            if (point_names[ends[0]] and i < 0) or (point_names[ends[1]] and j < 0):
                raise hou.NodeError("constraint %d holds a piece that is not in the pieces input" % k)
            if i < 0:
                i, j = j, i
            if i < 0 or i == j:
                skipped += 1
                continue
            a.append(i), b.append(j), point.append((pos[ends[0]] + pos[ends[1]]) / 2)
            kind.append(kinds[k] if kinds is not None else "Glue")
            strength.append(strengths[k] if strengths is not None else np.nan)
            area.append(areas[k] if areas is not None else np.nan)
    return ({"c_a": np.array(a, np.int64), "c_b": np.array(b, np.int64),
             "c_point": np.array(point, np.float64).reshape(-1, 3), "c_name": np.array(kind, dtype=str),
             "c_strength": np.array(strength, np.float64), "c_area": np.array(area, np.float64)}, skipped)


def export(pieces, constraints, path, fps, density=1000.0):
    """Write the scene file. Returns a short description (counts)."""
    scene = gather_pieces(pieces, density)
    cons, skipped = gather_constraints(constraints, scene["names"].tolist())
    scene.update(cons)
    scene["fps"] = np.float64(fps)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: scene[k] for k in KEYS})
    return {"pieces": len(scene["names"]), "triangles": len(scene["triangles"]), "constraints": len(scene["c_a"]),
            "constraints_skipped": skipped, "static": int((scene["active"] == 0).sum())}


def wsl_path(path):
    """C:\\a\\b -> /mnt/c/a/b."""
    p = Path(path).resolve()
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]


def solve(scene, rollout, frames=None, solver=None, settings=None, deterministic=False, distro="Ubuntu", echo=print):
    """Run the solver in WSL on a scene file. `settings`: {"glue.strength_per_area": 1e4, ...} overrides of
    configs/phase4_houdini.yaml. Returns the run's metrics (the `.json` beside the rollout)."""
    cmd = ["wsl", "-d", distro, "--", "bash", wsl_path(REPO / "tools/wsl/py.sh"), "tools/houdini/solve_scene.py",
           wsl_path(scene), wsl_path(rollout)]
    if frames is not None:
        cmd += ["--frames", str(int(frames))]
    if solver:
        cmd += ["--solver", solver]
    for key, value in (settings or {}).items():
        cmd += ["--set", "%s=%s" % (key, value)]
    if deterministic:
        cmd.append("--deterministic")
    report = Path(str(rollout) + ".json")
    if report.exists():
        report.unlink()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=flags)
    tail = []
    for line in proc.stdout:
        tail = (tail + [line.rstrip()])[-25:]
        if echo is not None and (line.startswith("frame ") or "pieces," in line or "ms/step" in line):
            echo(line.rstrip())
    code = proc.wait()
    if code != 0 and not report.exists():
        raise RuntimeError("the solver failed:\n" + "\n".join(tail))
    return json.loads(report.read_text())
