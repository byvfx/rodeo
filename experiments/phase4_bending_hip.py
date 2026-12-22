"""Phase 4, bending metal: export a hip's RBD Bullet Solver inputs to a RODEO scene file, and run that solver as it is
set up in the hip for the side-by-side (hython; the hip is only read, never saved).

    hython experiments/phase4_bending_hip.py <hip> <solver node> <out_dir> --frames N [--max-concavity M] [--no-bullet]

Writes <out_dir>/scene.npz (the solver's input 0, the packed pieces, and input 1, the constraint network, at the
solver's start frame, as the RODEO node would export them; the collision geometry of input 3, if any, becomes one
static piece named "collision"; with --max-concavity, each piece's surface is replaced by its Convex Decomposition, by
name, for RODEO's contact: curved pieces fold when they are shrunk, tools/houdini/README.md) and, unless --no-bullet, <out_dir>/bullet.npz in the format
of `rodeo.io.export.save_rollout` with bullet.json beside it (Houdini version, the solver's changed parameters, the
time). Bullet frame f of the hip is stored as frame f − start of the rollout, so frame 0 is the start for both.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import hou
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "houdini"))

import rodeo_scene  # noqa: E402
from solve_bullet import volume_centre  # noqa: E402


def piece_states(geometry, names):
    """(P (B,3), transform (B,3,3)) of the packed pieces in the order of `names`, named by a primitive or point `name`."""
    if geometry.findPrimAttrib("name") is not None:
        prims = {p.attribValue("name"): p for p in geometry.prims()}
    else:
        prims = {p.vertex(0).point().attribValue("name"): p for p in geometry.prims()}
    P = np.array([prims[n].vertex(0).point().position() for n in names], np.float64)
    M = np.array([prims[n].intrinsicValue("transform") for n in names], np.float64).reshape(-1, 3, 3)
    return P, M


def input_connection(solver, index):
    for c in solver.inputConnections():
        if c.inputIndex() == index:
            return c
    return None


def input_geometry(solver, index):
    c = input_connection(solver, index)
    return None if c is None else c.inputNode().geometry(c.outputIndex())


def with_collision(solver):
    """The solver's pieces, plus its collision input packed as one static piece "collision" (temporary nodes in the
    loaded hip, which is never saved)."""
    pieces, collision = input_connection(solver, 0), input_connection(solver, 3)
    if collision is None:
        return pieces.inputNode().geometry(pieces.outputIndex())
    parent = solver.parent()
    pack = parent.createNode("pack", "rodeo_collision_pack")
    pack.setInput(0, collision.inputNode(), collision.outputIndex())
    mark = parent.createNode("attribwrangle", "rodeo_collision_mark")
    mark.setInput(0, pack)
    mark.parm("class").set("point")
    mark.parm("snippet").set('s@name = "collision"; i@active = 0; f@density = 1000;')
    merge = parent.createNode("merge", "rodeo_with_collision")
    merge.setInput(0, pieces.inputNode(), pieces.outputIndex())
    merge.setInput(1, mark)
    return merge.geometry()


def convex_parts(solver, scene, max_concavity):
    """The scene with each moving piece's surface replaced by its convex parts (Convex Decomposition by `name`)."""
    pieces = input_connection(solver, 0)
    parent = solver.parent()
    unpack = parent.createNode("unpack", "rodeo_unpack")
    unpack.setInput(0, pieces.inputNode(), pieces.outputIndex())
    unpack.parm("transfer_attributes").set("name")
    split = parent.createNode("convexdecomposition", "rodeo_convex_parts")
    split.setInput(0, unpack)
    split.setParms({"usepieceattrib": 1, "pieceattrib": "name", "maxconcavity": max_concavity})
    if split.errors():
        raise RuntimeError("%s" % (split.errors(),))
    parts = rodeo_scene.gather_pieces(split.geometry())
    found = {str(n): b for b, n in enumerate(parts["names"])}
    points, triangles, point_piece, offset, count = [], [], [], 0, {}
    for b, n in enumerate(scene["names"]):
        source, k = (parts, found[str(n)]) if str(n) in found else (scene, b)
        mine = source["point_piece"] == k
        index = np.cumsum(mine) - 1
        tri = source["triangles"][mine[source["triangles"][:, 0]]]
        points.append(source["points"][mine])
        triangles.append(index[tri] + offset)
        point_piece.append(np.full(int(mine.sum()), b))
        offset += int(mine.sum())
        count[str(n)] = len(tri)
    out = dict(scene, points=np.concatenate(points), triangles=np.concatenate(triangles),
               point_piece=np.concatenate(point_piece))
    return out, sum(count.values())


def record_bullet(solver, scene, stem, frames, report):
    """Cook the solver from its start frame for `frames` frames and write <stem>.npz (a rollout of every piece of
    `scene`, in the format of `rodeo.io.export.save_rollout`; a piece named "collision" stays put) and <stem>.json."""
    start = int(solver.evalParm("startframe"))
    hou.setFrame(start)
    names = [str(n) for n in scene["names"]]
    moving = [n for n in names if n != "collision"]                  # the collision piece stays where it is
    rows = [names.index(n) for n in moving]
    com = np.array([volume_centre(scene["points"], scene["triangles"][scene["point_piece"][scene["triangles"][:, 0]] == b])
                    for b in range(len(names))])
    P0, M0 = piece_states(input_geometry(solver, 0), moving)
    if np.abs(M0 - np.eye(3)).max() > 1e-6:
        raise RuntimeError("the packed pieces carry a transform at the start; the rollout assumes they do not")
    p, A, seconds = [], [], 0.0
    for frame in range(start, start + frames + 1):
        t = time.perf_counter()
        hou.setFrame(frame)
        g = solver.geometry(0)
        seconds += time.perf_counter() - t
        if solver.errors():
            raise RuntimeError("%s" % (solver.errors(),))
        P, M = piece_states(g, moving)
        pf, Af = com.copy(), np.tile(np.eye(3), (len(names), 1, 1))
        pf[rows] = P + np.einsum("bj,bjk->bk", com[rows] - P0, M)
        Af[rows] = np.swapaxes(M, 1, 2)
        p.append(pf)
        A.append(Af)
    stem = Path(stem)
    np.savez_compressed(stem.with_suffix(".npz"), names=np.array(names), p=np.array(p), A=np.array(A), com_rest=com,
                        rest_points=scene["points"], faces=scene["triangles"], vertex_body=scene["point_piece"],
                        dt=1.0 / float(scene["fps"]), fps=float(scene["fps"]), meta=np.array("{'solver': 'bullet'}"))
    changed = {p.name(): p.eval() for p in solver.parms() if not p.isAtDefault()
               and p.parmTemplate().type() not in (hou.parmTemplateType.Folder, hou.parmTemplateType.FolderSet)}
    # broken constraints leave the network (they are deleted, not grouped)
    hou.setFrame(start)
    first = solver.geometry(1)
    total = len(first.prims()) if first is not None else 0
    hou.setFrame(start + frames)
    last = solver.geometry(1)
    broken = total - len(last.prims()) if last is not None and total else None
    report = {"solver": "bullet", "start_frame": start, "frames": frames, "seconds": seconds,
              "houdini": hou.applicationVersionString(), "changed_parms": changed, "broken": broken, **report}
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    print("bullet: %d frames in %.1f s, %s constraints broken" % (frames, seconds, broken), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hip")
    ap.add_argument("solver", help="the RBD Bullet Solver SOP, e.g. /obj/tube1/rbdbulletsolver1")
    ap.add_argument("out_dir")
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--max-concavity", type=float, default=None, help="metres; give RODEO convex parts")
    ap.add_argument("--no-bullet", action="store_true")
    args = ap.parse_args()
    try:
        hou.hipFile.load(args.hip, suppress_save_prompt=True, ignore_load_warnings=True)
    except hou.LoadWarning:
        pass
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    solver = hou.node(args.solver)
    start = int(solver.evalParm("startframe"))
    hou.setFrame(start)
    info = rodeo_scene.export(with_collision(solver), input_geometry(solver, 1), out / "scene.npz", fps=hou.fps())
    print("scene:", info, flush=True)
    if args.max_concavity:
        with np.load(out / "scene.npz", allow_pickle=False) as f:
            plain = {k: f[k] for k in f.files}
        np.savez_compressed(out / "scene_pieces.npz", **plain)         # the pieces as they are, for the pictures
        parted, triangles = convex_parts(solver, plain, args.max_concavity)
        np.savez_compressed(out / "scene.npz", **parted)
        info["triangles"], info["max_concavity"] = triangles, args.max_concavity
        print("convex parts: %d triangles" % triangles, flush=True)
    if args.no_bullet:
        return 0
    with np.load(out / ("scene_pieces.npz" if args.max_concavity else "scene.npz"), allow_pickle=False) as f:
        scene = {k: f[k] for k in f.files}
    record_bullet(solver, scene, out / "bullet", args.frames, {"hip": args.hip, "node": args.solver, "scene": info})
    return 0


if __name__ == "__main__":
    sys.exit(main())
