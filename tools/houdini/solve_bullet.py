"""Run a RODEO scene file in Houdini's RBD Bullet Solver, for comparison (hython).

    hython tools/houdini/solve_bullet.py <scene.npz> <out_dir> --config <bullet.json> [--only fine]

The scene file is the one the bridge writes (rodeo/io/scene.py): same pieces, masses, start velocities and glue
network. For every setup in the config's `setups` and every strength in `strength` it writes
<out_dir>/<setup>_<strength>.npz, in the format of `rodeo.io.export.save_rollout`, and `.json` beside it. experiments/phase4_bullet_ab.py writes the config, from its
`bullet` section, as JSON (Houdini's Python has no yaml), and runs this. A setup is solver parameters, plus optionally
`attribs`: point attributes of every piece (such as bullet_georep: concave), and `proxy`: an .npz with points, triangles
and point_piece to collide with in place of the pieces' own surfaces (convex parts of a concave piece).
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import hou
import numpy as np


def volume_centre(points, triangles):
    a, b, c = (points[triangles[:, k]] for k in range(3))
    six = np.einsum("ij,ij->i", a, np.cross(b, c))
    return (six[:, None] * (a + b + c)).sum(0) / 4.0 / six.sum()


def pieces_geometry(scene):
    geo = hou.Geometry()
    name = geo.addAttrib(hou.attribType.Prim, "name", "")
    points = geo.createPoints([hou.Vector3(*map(float, p)) for p in scene["points"]])
    for t in scene["triangles"]:
        poly = geo.createPolygon()
        for k in t[::-1]:                              # Houdini winds clockwise seen from outside
            poly.addVertex(points[int(k)])
        poly.setAttribValue(name, str(scene["names"][scene["point_piece"][t[0]]]))
    return geo


def constraints_geometry(scene, strength, half_life, propagation):
    geo = hou.Geometry()
    name = geo.addAttrib(hou.attribType.Point, "name", "")
    kinds = {"constraint_name": "Glue", "constraint_type": "all"}
    values = {"strength": strength, "impulse_halflife": half_life, "propagate_rate": propagation}
    prim = {k: geo.addAttrib(hou.attribType.Prim, k, "") for k in kinds}
    prim.update({k: geo.addAttrib(hou.attribType.Prim, k, 0.0) for k in values})
    iterations = geo.addAttrib(hou.attribType.Prim, "propagationiterations", 1)
    factor = np.nan_to_num(scene["c_strength"], nan=1.0)
    for a, b, p, f in zip(scene["c_a"], scene["c_b"], scene["c_point"], factor):
        line = geo.createPolygon(is_closed=False)
        for piece in (a, b):
            point = geo.createPoint()
            point.setPosition(hou.Vector3(*map(float, p)))
            point.setAttribValue(name, str(scene["names"][piece]) if piece >= 0 else "")
            line.addVertex(point)
        for k, v in {**kinds, **values, "strength": strength * float(f) if f >= 0 else -1.0}.items():
            line.setAttribValue(prim[k], v)
        line.setAttribValue(iterations, 1)
    return geo


def build(scene, folder):
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(float(scene["fps"]))
    geo = hou.node("/obj").createNode("geo", "bullet")
    read = geo.createNode("file", "pieces")               # written per setup
    pack = geo.createNode("pack", "pack")
    pack.setInput(0, read)
    pack.setParms({"packbyname": 1, "nameattribute": "name", "transfer_attributes": "name"})
    start = geo.createNode("python", "start")
    start.setInput(0, pack)
    rows = {str(n): (tuple(map(float, v)), tuple(map(float, w)), float(d), int(a)) for n, v, w, d, a in
            zip(scene["names"], scene["v"], scene["w"], scene["density"], scene["active"])}
    start.parm("python").set(
        "geo = hou.pwd().geometry()\nrows = %r\n"
        "name = geo.addAttrib(hou.attribType.Point, 'name', '')\n"
        "v = geo.addAttrib(hou.attribType.Point, 'v', (0.0, 0.0, 0.0))\n"
        "w = geo.addAttrib(hou.attribType.Point, 'w', (0.0, 0.0, 0.0))\n"
        "d = geo.addAttrib(hou.attribType.Point, 'density', 0.0)\n"
        "a = geo.addAttrib(hou.attribType.Point, 'active', 1)\n"
        "for prim in geo.prims():\n"
        "    n = prim.attribValue('name'); p = prim.vertex(0).point(); r = rows[n]\n"
        "    p.setAttribValue(name, n)\n"
        "    for attrib, value in zip((v, w, d, a), r): p.setAttribValue(attrib, value)\n" % rows)
    glue = geo.createNode("file", "glue")
    extra = geo.createNode("python", "extra")              # the setup's own attributes
    extra.setInput(0, start)
    solver = geo.createNode("rbdbulletsolver", "solver")
    return geo, extra, glue, solver


def piece_states(geometry, names):
    """(P (B,3), transform (B,3,3)) of the packed pieces, in the order of `names`."""
    prims = {p.attribValue("name"): p for p in geometry.prims()}          # (the solver drops the point `name`)
    P = np.array([prims[n].vertex(0).point().position() for n in names], np.float64)
    M = np.array([prims[n].intrinsicValue("transform") for n in names], np.float64).reshape(-1, 3, 3)
    return P, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("out_dir")
    ap.add_argument("--config", required=True, help="JSON with the config's `bullet` section, and `frames`")
    ap.add_argument("--only", default=None, help="one setup")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.scene, allow_pickle=False) as f:
        scene = {k: f[k] for k in f.files}
    names = [str(n) for n in scene["names"]]
    com = np.array([volume_centre(scene["points"], scene["triangles"][scene["point_piece"][scene["triangles"][:, 0]] == b])
                    for b in range(len(names))])
    with tempfile.TemporaryDirectory() as tmp:
        geo, start, glue, solver = build(scene, Path(tmp))
        for setup, parms in cfg["setups"].items():
            if args.only and setup != args.only:
                continue
            parms = dict(parms)
            attribs, proxy = parms.pop("attribs", {}), parms.pop("proxy", None)
            shape = scene
            if proxy:
                with np.load(proxy, allow_pickle=False) as f:
                    shape = {**scene, **{k: f[k] for k in f.files}}
            file = Path(tmp) / ("pieces_%s.bgeo.sc" % setup)
            pieces_geometry(shape).saveToFile(str(file).replace("\\", "/"))
            geo.node("pieces").parm("file").set(str(file).replace("\\", "/"))
            start.parm("python").set("geo = hou.pwd().geometry()\nfor k, v in %r.items():\n"
                                     "    geo.addAttrib(hou.attribType.Point, k, v)\n" % attribs)
            for strength in cfg["strength"]:
                # a fresh solver per run: nothing of the last run's simulation is left in it
                solver.destroy()
                solver = geo.createNode("rbdbulletsolver", "solver")
                solver.setInput(0, start)
                if len(scene["c_a"]):
                    solver.setInput(1, glue)
                file = Path(tmp) / ("glue_%s_%g.bgeo.sc" % (setup, strength))
                constraints_geometry(scene, float(strength), cfg["half_life"], cfg["propagation_rate"]).saveToFile(
                    str(file).replace("\\", "/"))
                glue.parm("file").set(str(file).replace("\\", "/"))
                solver.setParms({**cfg["parms"], **parms})
                hou.setFrame(1)
                P0, M0 = piece_states(start.geometry(), names)
                if np.abs(M0 - np.eye(3)).max() > 1e-6:
                    raise RuntimeError("the pieces do not start at rest")
                p, A, left, seconds = [], [], [], 0.0
                for frame in range(1, cfg["frames"] + 2):
                    t = time.perf_counter()
                    hou.setFrame(frame)
                    solver.cook(force=False)
                    g = solver.geometry(0)
                    seconds += time.perf_counter() - t
                    if solver.errors():
                        raise RuntimeError("%s" % (solver.errors(),))
                    P, M = piece_states(g, names)
                    p.append(P + np.einsum("bj,bjk->bk", com - P0, M))          # row vectors: x = P + (x0 - P0) M
                    A.append(np.swapaxes(M, 1, 2))
                    network = solver.geometry(1) if len(scene["c_a"]) else None
                    gone = network.findPrimGroup("broken") if network is not None else None
                    left.append(0 if network is None else len(network.prims()) - (len(gone.prims()) if gone is not None else 0))
                name = "%s_%g" % (setup, strength)
                np.savez_compressed(out / (name + ".npz"), names=np.array(names), p=np.array(p), A=np.array(A), com_rest=com,
                                    rest_points=scene["points"], faces=scene["triangles"], vertex_body=scene["point_piece"],
                                    dt=1.0 / float(scene["fps"]), fps=float(scene["fps"]), meta=np.array("{'solver': 'bullet'}"))
                total = len(scene["c_a"])
                report = {"status": "complete", "solver": "bullet", "setup": setup, "strength": strength, "constraints": total,
                          "broken": total - left[-1], "broken_per_frame": [total - n for n in left], "seconds": seconds,
                          "frames": cfg["frames"], "houdini": hou.applicationVersionString(), "parms": {**cfg["parms"], **parms}, "attribs": attribs, "proxy": bool(proxy)}
                (out / (name + ".json")).write_text(json.dumps(report, indent=1))
                print("%s: %d of %d broken, %.1f s" % (name, total - left[-1], total, seconds), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
