"""Phase 4 bridge, end to end inside Houdini: fracture a wall, glue it, throw a ball, solve in WSL, play back.

    hython tools/houdini/verify_bridge.py <out_dir> [--frames 48] [--pieces 40] [--solver newton] [--render]

Builds: box -> Voronoi Fracture -> Assemble (packed) + a packed sphere with `v`; Connect Adjacent Pieces ->
`constraint_name` = Glue. Exports with rodeo_scene.py, solves, drives the same packed pieces with
rodeo_apply.py, and checks the unpacked points in Houdini against x = p + A (x_rest − com_rest) from the
rollout at several frames. Saves <out_dir>/bridge.hip and metrics.json. Exit code 1 if a check fails.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import hou
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rodeo_scene  # noqa: E402
import verify_rollout  # noqa: E402

POSITION_TOL = 1e-4   # metres: Houdini stores P and the packed transform in float32


def wrangle(parent, name, source, snippet, cls=0, second=None):
    node = parent.createNode("attribwrangle", name)
    node.setInput(0, source)
    if second is not None:
        node.setInput(1, second)
    node.parm("class").set(cls)
    node.parm("snippet").set(snippet)
    return node


def build(pieces, ball_speed, fps):
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(fps)
    geo = hou.node("/obj").createNode("geo", "rodeo_bridge")
    box = geo.createNode("box", "wall")
    box.parmTuple("size").set((1.2, 0.8, 0.12))
    box.parmTuple("t").set((0.0, 0.4, 0.0))
    seeds = wrangle(geo, "cell_points", box, (
        "for (int i = 0; i < %d; i++)\n"
        "    addpoint(0, set(fit01(rand(i + 0.1), -0.6, 0.6), fit01(rand(i + 0.4), 0.0, 0.8), fit01(rand(i + 0.7), -0.06, 0.06)));\n"
        "for (int i = 0; i < 8; i++) removepoint(0, i);\n" % pieces), cls=0)   # 0: detail
    fracture = geo.createNode("voronoifracture", "fracture")
    fracture.setInput(0, box)
    fracture.setInput(1, seeds)
    assemble = geo.createNode("assemble", "pack_pieces")
    assemble.setInput(0, fracture)
    assemble.parm("pack_geo").set(1)
    sphere = geo.createNode("sphere", "ball")
    sphere.parm("type").set(1)                      # polygons
    sphere.parm("freq").set(4)
    sphere.parmTuple("rad").set((0.1, 0.1, 0.1))
    sphere.parmTuple("t").set((0.0, 0.45, 0.6))
    named = wrangle(geo, "ball_name", sphere, 's@name = "ball";', cls=1)     # 1: primitives
    pack = geo.createNode("pack", "pack_ball")
    pack.setInput(0, named)
    pack.parm("packbyname").set(1)
    pack.parm("nameattribute").set("name")
    pack.parm("transfer_attributes").set("name")
    thrown = wrangle(geo, "ball_velocity", pack, "v@v = set(0, 0, -%g); f@density = 3000;" % ball_speed, cls=2)   # 2: points
    merge = geo.createNode("merge", "pieces")
    merge.setInput(0, assemble)
    merge.setInput(1, thrown)
    connect = geo.createNode("connectadjacentpieces", "connect")
    connect.setInput(0, fracture)
    connect.parm("connecttype").set(1)              # adjacent pieces from surface points
    glue = wrangle(geo, "glue", connect, 's@constraint_name = "Glue";', cls=1)
    geo.layoutChildren()
    return geo, merge, glue


def check_playback(node, data, scene, start=1):
    """Compare the packed pieces `node` shows with the rollout, at five frames: ([{frame, max_error_m,
    max_displacement_m}], whether exactly the rollout's pieces are shown). Stored frame 0 is Houdini frame `start`."""
    # Houdini shows the original pieces; the file moves the shrunk ones. Both follow x = p + A (x_rest − com_rest).
    frames = len(data["p"])
    names = [str(n) for n in data["names"]]
    rows, piece_points = [], None
    for frame in sorted({0, frames // 4, frames // 2, 3 * frames // 4, frames - 1}):
        hou.setFrame(frame + start)
        named, _ = rodeo_scene._resolved_names(node.geometry())        # Assemble names points, not primitives
        g = rodeo_scene._verb("unpack", named, transfer_attributes="name")
        if node.errors() or node.warnings():
            raise RuntimeError(f"{node.path()}: {node.errors() or node.warnings()}")
        if piece_points is None:
            sets = {}
            for name, prim in zip(g.primStringAttribValues("name"), g.prims()):
                sets.setdefault(name, set()).update(v.point().number() for v in prim.vertices())
            piece_points = {name: sorted(numbers) for name, numbers in sets.items()}
        pts = np.array(g.pointFloatAttribValues("P"), np.float64).reshape(-1, 3)
        worst, moved = 0.0, 0.0
        for b, name in enumerate(names):
            rest = scene["points"][scene["point_piece"] == b]
            want = data["p"][frame][b] + (rest - data["com_rest"][b]) @ data["A"][frame][b].T
            have = pts[piece_points[name]]
            if not (np.isfinite(have).all() and np.isfinite(want).all()):
                raise RuntimeError(f"{name}: non-finite positions at stored frame {frame}")
            d = np.linalg.norm(want[:, None, :] - have[None, :, :], axis=-1)
            worst = max(worst, float(d.min(1).max()), float(d.min(0).max()))
            moved = max(moved, float(np.linalg.norm(want - rest, axis=1).max()))
        rows.append({"frame": int(frame), "max_error_m": worst, "max_displacement_m": moved})
        print(rows[-1], flush=True)
    return rows, set(names) == set(piece_points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--pieces", type=int, default=40)
    ap.add_argument("--ball-speed", type=float, default=6.0)
    ap.add_argument("--solver", default="newton")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fps = 24.0
    geo, pieces, glue = build(args.pieces, args.ball_speed, fps)
    hou.setFrame(1)
    scene_path, rollout_path = out / "scene.npz", out / "rollout.npz"
    info = rodeo_scene.export(pieces.geometry(), glue.geometry(), scene_path, fps)
    print("exported", info, flush=True)
    settings = dict(item.split("=", 1) for item in args.set)
    metrics = rodeo_scene.solve(scene_path, rollout_path, frames=args.frames, solver=args.solver, settings=settings)
    data = {k: v for k, v in np.load(rollout_path, allow_pickle=False).items()}
    scene = {k: v for k, v in np.load(scene_path, allow_pickle=False).items()}

    apply = verify_rollout.python_sop(geo, "rodeo_apply", "rodeo_apply.py", rollout_path, source=pieces)
    apply.setDisplayFlag(True)
    apply.setRenderFlag(True)
    geo.layoutChildren()
    frames = len(data["p"])
    hou.playbar.setFrameRange(1, frames)
    hou.playbar.setPlaybackRange(1, frames)

    rows, names_shown = check_playback(apply, data, scene)
    ok = (metrics.get("status") == "complete" and all(r["max_error_m"] < POSITION_TOL for r in rows)
          and rows[-1]["max_displacement_m"] > 0.01 and names_shown)
    hou.hipFile.save(str(out / "bridge.hip").replace("\\", "/"))
    if args.render:
        expected = dict(data)
        expected["rest_points"], expected["vertex_body"] = scene["points"], scene["point_piece"]
        verify_rollout.find_ffmpeg()
        frames_dir = verify_rollout.render(geo, expected, out, "bridge", (1280, 720))
        verify_rollout.encode(frames_dir, out / "bridge.mp4", float(data["fps"]))
        shutil.rmtree(frames_dir)
    report = {"houdini": hou.applicationVersionString(), "export": info, "frames": rows, "ok": bool(ok),
              "solver": {k: metrics.get(k) for k in ("status", "pieces", "triangles", "constraints", "broken", "steps",
                                                      "substeps", "dt", "ms_per_step_mean", "iterations_mean",
                                                      "residual_rel_median", "penetration_mm_max", "gpu", "solver")}}
    (out / "metrics.json").write_text(json.dumps(report, indent=1))
    print("OK" if ok else "FAILED", json.dumps(report["solver"]), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
