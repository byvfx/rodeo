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
primitive attributes `constraint_name` (Glue and Soft are read), `strength` (negative = unbreakable) and `area`
are optional; primitives in the `broken` group are left out. The attributes RBD Constraint Properties writes for Soft
constraints, next constraints and the glue impulse (HOUDINI_NUMBERS, HOUDINI_STRINGS) go into the file when present.
"""
import json
import os
import queue
import shlex
import subprocess
import threading
import time
import uuid
from pathlib import Path

import hou
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
STOP_SECONDS = 180      # a cancelled solver may still be starting up, or inside a long step
KEYS = ("names", "points", "triangles", "point_piece", "active", "density", "v", "w",
        "c_a", "c_b", "c_point", "c_name", "c_strength", "c_area", "fps")
# as in rodeo/io/scene.py (this side does not import the solver)
HOUDINI_NUMBERS = ("restlength", "stiffness", "dampingratio", "enableangular", "angularstiffness", "angulardampingratio",
                   "enableplasticity", "plasticthreshold", "plasticthresholdratio", "plasticrate", "plastichardening",
                   "enableangularplasticity", "angularplasticthreshold", "angularplasticrate", "angularplastichardening",
                   "impulse_halflife", "propagate_rate", "propagationiterations")
HOUDINI_STRINGS = ("constraint_type", "next_constraint_name", "next_constraint_type")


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
    """c_a, c_b, c_point, c_name, c_strength, c_area and the ca_ columns from the constraint network (geo may be None)."""
    a, b, point, kind, strength, area = [], [], [], [], [], []
    extra = {n: [] for n in HOUDINI_NUMBERS + HOUDINI_STRINGS}
    sources = {}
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
        for n in HOUDINI_NUMBERS:
            attrib = geo.findPrimAttrib(n)
            if attrib is not None and attrib.size() == 1 and attrib.dataType() in (hou.attribData.Float, hou.attribData.Int):
                sources[n] = geo.primFloatAttribValues(n) if attrib.dataType() == hou.attribData.Float else geo.primIntAttribValues(n)
        for n in HOUDINI_STRINGS:
            attrib = geo.findPrimAttrib(n)
            if attrib is not None and attrib.dataType() == hou.attribData.String:
                sources[n] = geo.primStringAttribValues(n)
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
            for n in HOUDINI_NUMBERS:
                extra[n].append(float(sources[n][k]) if n in sources else np.nan)
            for n in HOUDINI_STRINGS:
                extra[n].append(sources[n][k] if n in sources else "")
    return ({"c_a": np.array(a, np.int64), "c_b": np.array(b, np.int64),
             "c_point": np.array(point, np.float64).reshape(-1, 3), "c_name": np.array(kind, dtype=str),
             "c_strength": np.array(strength, np.float64), "c_area": np.array(area, np.float64),
             **{"ca_" + n: np.array(extra[n], np.float64) for n in HOUDINI_NUMBERS},
             **{"ca_" + n: np.array(extra[n], dtype=str) for n in HOUDINI_STRINGS}}, skipped)


def export(pieces, constraints, path, fps, density=1000.0):
    """Write the scene file. Returns a short description (counts)."""
    scene = gather_pieces(pieces, density)
    cons, skipped = gather_constraints(constraints, scene["names"].tolist())
    scene.update(cons)
    scene["fps"] = np.float64(fps)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: scene[k] for k in KEYS}, **{k: v for k, v in scene.items() if k.startswith("ca_")})
    return {"pieces": len(scene["names"]), "triangles": len(scene["triangles"]), "constraints": len(scene["c_a"]),
            "constraints_skipped": skipped, "static": int((scene["active"] == 0).sum())}


def wsl_path(path):
    """C:\\a\\b -> /mnt/c/a/b."""
    p = Path(path).resolve()
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]


class Cancelled(Exception):
    """The caller cancelled before the solver finished a single frame."""


def _arguments(scene, rollout, frames, solver, settings, deterministic):
    args = ["tools/houdini/solve_scene.py", scene, rollout, "--stop-on-eof"]
    if frames is not None:
        args += ["--frames", str(int(frames))]
    if solver:
        args += ["--solver", solver]
    for key, value in (settings or {}).items():
        args += ["--set", "%s=%s" % (key, "null" if value is None else value)]
    return args + (["--deterministic"] if deterministic else [])


def _run(cmd, echo, cancelled):
    """Run a command, hand its lines to `echo`, and close its standard input once `cancelled()` is true.
    Returns (exit code, last lines)."""
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    lines = queue.Queue()

    def read():
        for line in proc.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    tail, deadline = [], None
    try:
        while True:
            try:
                line = lines.get(timeout=0.2)
                if line is None:
                    break
                tail = (tail + [line])[-25:]
                if echo is not None:
                    echo(line)
            except queue.Empty:
                pass
            if deadline is None and cancelled is not None and cancelled():
                proc.stdin.close()                         # the solver finishes its step, writes what it has and stops
                deadline = time.monotonic() + STOP_SECONDS
            if deadline is not None and time.monotonic() > deadline:
                proc.kill()
                raise RuntimeError("the solver did not stop within %d s of being cancelled" % STOP_SECONDS)
        return proc.wait(), tail
    finally:
        if not proc.stdin.closed:
            proc.stdin.close()


def _call(cmd, what):
    done = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    if done.returncode:
        raise RuntimeError("%s failed:\n%s" % (what, done.stdout.strip()))


def solve(scene, rollout, frames=None, solver=None, settings=None, deterministic=False, distro="Ubuntu",
          host=None, port=None, repo="/mnt/c/rodeo", echo=print, cancelled=None):
    """Run the solver on a scene file, in WSL here or, with `host`, on another computer over SSH (key login; `repo`:
    its checkout, seen from the shell SSH lands in). `settings`: {"glue.strength_per_area": 1e4, ...} overrides of
    configs/phase4_houdini.yaml. `echo` gets every line the solver prints; `cancelled` is asked a few times a second,
    and once it returns true the solver stops and the frames it finished are kept. Returns the run's metrics (the
    `.json` beside the rollout). The old rollout is replaced only when a new one is there."""
    scene, rollout = Path(scene).resolve(), Path(rollout).resolve()
    rollout.parent.mkdir(parents=True, exist_ok=True)
    part = rollout.with_name(rollout.stem + ".part.npz")
    part_report, report = Path(str(part) + ".json"), Path(str(rollout) + ".json")
    for old in (part, part_report):
        old.unlink(missing_ok=True)
    extra = (frames, solver, settings, deterministic)
    if host:
        ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"] + (["-p", str(port)] if port else []) + [host]
        scp = ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"] + (["-P", str(port)] if port else [])
        folder = "/tmp/rodeo_bridge_" + uuid.uuid4().hex
        there = folder + "/rollout.npz"
        _call(ssh + ["mkdir " + folder], "connecting to " + host)
        try:
            _call(scp + [str(scene), "%s:%s/scene.npz" % (host, folder)], "sending the scene")
            args = ["bash", repo.rstrip("/") + "/tools/wsl/py.sh"] + _arguments(folder + "/scene.npz", there, *extra)
            code, tail = _run(ssh + [" ".join(shlex.quote(a) for a in args)], echo, cancelled)
            if subprocess.run(ssh + ["test -f %s.json" % there], stdin=subprocess.DEVNULL, creationflags=NO_WINDOW).returncode == 0:
                _call(scp + ["%s:%s" % (host, there), str(part)], "fetching the rollout")
                _call(scp + ["%s:%s.json" % (host, there), str(part_report)], "fetching the metrics")
        finally:
            subprocess.run(ssh + ["rm -rf " + folder], stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    else:
        code, tail = _run(["wsl", "-d", distro, "--", "bash", wsl_path(REPO / "tools/wsl/py.sh")]
                          + _arguments(wsl_path(scene), wsl_path(part), *extra), echo, cancelled)
    if not (part.exists() and part_report.exists()):
        raise RuntimeError("the solver failed (exit code %s):\n%s" % (code, "\n".join(tail)))
    metrics = json.loads(part_report.read_text())
    if metrics["steps_done"] < metrics["substeps"] and str(metrics["status"]).startswith("stopped"):
        part.unlink(), part_report.unlink()
        raise Cancelled("cancelled before the first frame was done")
    os.replace(part, rollout)
    os.replace(part_report, report)
    return metrics
