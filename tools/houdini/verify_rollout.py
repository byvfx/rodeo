"""Run the RODEO Houdini loader inside Houdini and check it against the file (HANDOFF Phase 1 exit item).

    hython tools/houdini/verify_rollout.py <rollout.npz> <out_dir> [--render] [--frames 0,30,60]

Builds the network the README describes (Python SOP rest geometry -> Pack by name -> Python SOP apply),
using the two scripts in this folder unchanged, then:

  * compares the unpacked point positions at several frames with x = p + A (x_rest - com_rest) computed
    straight from the file, piece by piece;
  * checks that the polygons face outward (Houdini normals point away from each piece's centre);
  * saves the scene as <out_dir>/<name>.hip, and with --render a viewport video <out_dir>/<name>.mp4.

Writes <out_dir>/<name>_houdini_check.json. Exit code 1 if a check fails.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import hou
import numpy as np

HERE = Path(__file__).resolve().parent
POSITION_TOL = 1e-4   # metres. Houdini stores P and the packed transform in float32.


def expected_points(data, frame):
    vb = data["vertex_body"]
    rel = data["rest_points"] - data["com_rest"][vb]
    return data["p"][frame][vb] + np.einsum("nij,nj->ni", data["A"][frame][vb], rel)


def python_sop(parent, name, script, npz, source=None):
    node = parent.createNode("python", name)
    group = node.parmTemplateGroup()
    group.append(hou.StringParmTemplate("npz", "Rollout (.npz)", 1, string_type=hou.stringParmType.FileReference))
    if source is not None:
        group.append(hou.IntParmTemplate("frame_offset", "Frame Offset", 1, default_value=(1,)))
    node.setParmTemplateGroup(group)
    node.parm("npz").set(str(npz).replace("\\", "/"))
    node.parm("python").set((HERE / script).read_text(encoding="utf-8"))
    if source is not None:
        node.setInput(0, source)
    return node


def build_network(npz, data):
    hou.hipFile.clear(suppress_save_prompt=True)
    frames = len(data["p"])
    hou.setFps(float(data["fps"]))
    hou.playbar.setFrameRange(1, frames)
    hou.playbar.setPlaybackRange(1, frames)
    geo = hou.node("/obj").createNode("geo", "rodeo_rollout")
    rest = python_sop(geo, "rodeo_build_rest", "rodeo_build_rest.py", npz)
    colour = geo.createNode("attribwrangle", "colour_by_piece")
    colour.setInput(0, rest)
    colour.parm("class").set(1)   # primitives
    colour.parm("snippet").set(
        "float h = random_shash(s@name) % 100003;\n"
        "@Cd = hsvtorgb(rand(h), fit01(rand(h + 0.5), 0.35, 0.6), fit01(rand(h + 0.25), 0.75, 0.95));\n")
    facet = geo.createNode("normal", "faceted_normals")   # vertex normals, so flat faces shade flat
    facet.setInput(0, colour)
    facet.parm("cuspangle").set(40)
    pack = geo.createNode("pack", "pack_by_name")
    pack.setInput(0, facet)
    pack.parm("packbyname").set(1)
    pack.parm("nameattribute").set("name")
    pack.parm("transfer_attributes").set("name Cd")
    apply = python_sop(geo, "rodeo_apply", "rodeo_apply.py", npz, source=pack)
    unpack = geo.createNode("unpack", "unpack_for_check")
    unpack.setInput(0, apply)
    unpack.parm("transfer_attributes").set("name")
    apply.setDisplayFlag(True)
    apply.setRenderFlag(True)
    geo.layoutChildren()
    return geo, apply, unpack


def non_finite_frames(data):
    """Stored frames whose positions or matrices hold a NaN or an infinity (a diverged rollout)."""
    frames = len(data["p"])
    bad = ~(np.isfinite(data["p"]).reshape(frames, -1).all(1) & np.isfinite(data["A"]).reshape(frames, -1).all(1))
    return np.flatnonzero(bad).tolist()


def check_frames(data, apply, unpack, frames):
    names = [str(n) for n in data["names"]]
    vb = data["vertex_body"]
    piece_points = None   # Houdini point numbers of each piece; the topology does not change over time
    rows = []
    for frame in frames:
        hou.setFrame(frame + 1)
        try:
            unpack.cook(force=True)
        except hou.OperationFailed:
            pass
        for node in (*unpack.inputAncestors(), unpack):
            if node.errors() or node.warnings():
                raise RuntimeError(f"{node.path()}: {node.errors() or node.warnings()}")
        g = unpack.geometry()
        if g.findPrimAttrib("name") is None:
            raise RuntimeError("unpacked geometry has no primitive `name` attribute")
        if piece_points is None:
            sets = {}
            for name, prim in zip(g.primStringAttribValues("name"), g.prims()):
                sets.setdefault(name, set()).update(v.point().number() for v in prim.vertices())
            piece_points = {name: sorted(numbers) for name, numbers in sets.items()}
        pts = np.array(g.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
        want = expected_points(data, frame)
        worst, moved = 0.0, 0.0
        for b, name in enumerate(names):
            have = pts[piece_points[name]]
            ref = want[vb == b]
            if len(have) != len(ref):
                raise RuntimeError(f"{name}: {len(have)} points in Houdini, {len(ref)} in the file")
            # Nearest-point distance both ways, so the check does not rely on Houdini keeping the point order.
            # A NaN must not slip through: Python's max(0.0, nan) is 0.0, and a row of NaN distances has no
            # meaningful nearest point either.
            if not (np.isfinite(have).all() and np.isfinite(ref).all()):
                raise RuntimeError(f"{name}: non-finite point positions at stored frame {frame}")
            d = np.linalg.norm(ref[:, None, :] - have[None, :, :], axis=-1)
            worst = max(worst, float(d.min(1).max()), float(d.min(0).max()))
            moved = max(moved, float(np.linalg.norm(ref - data["rest_points"][vb == b], axis=1).max()))
        rows.append({"frame": int(frame), "max_error_m": worst, "max_displacement_m": moved})
    return rows


def check_winding(apply):
    """Fraction of polygons whose Houdini normal points away from its piece's centre (convex pieces: 1.0)."""
    rest = apply.node("../rodeo_build_rest")   # the rest geometry, before packing
    g = rest.geometry()
    names = g.primStringAttribValues("name")
    pts = np.array(g.pointFloatAttribValues("P"), dtype=np.float64).reshape(-1, 3)
    tri = np.array([[v.point().number() for v in prim.vertices()] for prim in g.prims()])
    normals = np.array([tuple(prim.normal()) for prim in g.prims()])
    centres = pts[tri].mean(1)
    outward = 0
    for name in set(names):
        mask = np.array([n == name for n in names])
        centre = pts[np.unique(tri[mask])].mean(0)
        outward += int((np.einsum("ij,ij->i", normals[mask], centres[mask] - centre) > 0).sum())
    return outward / len(names)


def render(geo, data, out_dir, name, size):
    # Every stored frame, not a sample: a piece thrown through the edge of the picture between two samples
    # would be cropped there.
    pts = np.concatenate([expected_points(data, f) for f in range(len(data["p"]))])
    lo, hi = pts.min(0), pts.max(0)
    centre, span = (lo + hi) / 2, float((hi - lo).max())
    ground = hou.node("/obj").createNode("geo", "ground")
    grid = ground.createNode("grid")
    grid.parmTuple("size").set((80 * span, 80 * span))   # large enough that no horizon shows
    grid.parmTuple("t").set((centre[0], 0.0, centre[2]))
    shade = ground.createNode("color")
    shade.setInput(0, grid)
    shade.parmTuple("color").set((0.82, 0.82, 0.80))
    shade.setDisplayFlag(True)
    shade.setRenderFlag(True)
    cam = hou.node("/obj").createNode("cam", "cam1")
    cam.parmTuple("res").set(size)
    # Pull back along a fixed direction just far enough that every point of every frame is in view.
    out = hou.Vector3(1.0, 0.75, 1.3).normalized()
    basis = _look_at(out, hou.Vector3(0, 0, 0))
    x, y, z = (np.array(basis.asTupleOfTuples()[i][:3]) for i in range(3))
    tan_h = 0.5 * cam.parm("aperture").eval() / cam.parm("focal").eval()
    tan_v = tan_h * size[1] / size[0]
    margin = 0.88
    for _ in range(8):   # near pieces look larger, so slide the target until the picture is centred
        rel = pts - centre
        distance = float(np.max(rel @ z + np.maximum(np.abs(rel @ x) / (tan_h * margin),
                                                     np.abs(rel @ y) / (tan_v * margin))))
        depth = distance - rel @ z
        u, v = (rel @ x) / depth, (rel @ y) / depth
        centre = centre + distance * (0.5 * (u.min() + u.max()) * x + 0.5 * (v.min() + v.max()) * y)
    rel = pts - centre
    distance = float(np.max(rel @ z + np.maximum(np.abs(rel @ x) / (tan_h * margin),
                                                 np.abs(rel @ y) / (tan_v * margin))))
    eye = hou.Vector3(*centre) + out * distance
    cam.setWorldTransform(_look_at(eye, hou.Vector3(*centre)))
    light = hou.node("/obj").createNode("hlight", "key")
    light.parm("light_type").set("distant")
    light.parmTuple("r").set((-55, 25, 0))
    light.parm("light_intensity").set(1.6)
    fill = hou.node("/obj").createNode("envlight", "fill")
    fill.parm("light_intensity").set(0.55)
    hou.node("/obj").layoutChildren()
    frames_dir = out_dir / f"{name}_frames"
    # A run that failed while encoding leaves its frames behind; a shorter rollout rendered over them would
    # get the old tail appended. Start from an empty folder.
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    rop = hou.node("/out").createNode("opengl", "viewport_video")
    rop.parm("camera").set(cam.path())
    rop.parm("trange").set(1)
    rop.parmTuple("f").deleteAllKeyframes()
    rop.parmTuple("f").set((1, len(data["p"]), 1))
    rop.parm("picture").set(str(frames_dir / "f.$F4.png").replace("\\", "/"))
    rop.parm("tres").set(1)
    rop.parmTuple("res").set(size)
    for parm, value in (("hqlighting", 1), ("shadows", 1), ("ambocclusion", 1), ("aamode", 4)):
        rop.parm(parm).set(value)
    rop.render()
    return frames_dir


def _look_at(eye, target):
    z = (eye - target).normalized()
    x = hou.Vector3(0, 1, 0).cross(z).normalized()
    y = z.cross(x)
    return hou.Matrix4(((x[0], x[1], x[2], 0), (y[0], y[1], y[2], 0), (z[0], z[1], z[2], 0),
                        (eye[0], eye[1], eye[2], 1)))


def find_ffmpeg():
    """Path of ffmpeg, which turns the rendered frames into the video; without it --render cannot deliver."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found on PATH: --render needs it to write the video")
    return ffmpeg


def encode(frames_dir, out_path, fps):
    ffmpeg = find_ffmpeg()
    # Encode to a side file and move it into place on success: a failed encode must neither leave a partial
    # video under the final name nor destroy the one from an earlier run.
    partial = out_path.with_name(out_path.stem + ".partial" + out_path.suffix)
    try:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", "1",
                        "-i", str(frames_dir / "f.%04d.png"), "-pix_fmt", "yuv420p", "-crf", "18", str(partial)],
                       check=True)
    except BaseException:
        if partial.is_file():
            partial.unlink()
        raise
    partial.replace(out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--frames", default=None, help="stored frames to compare, comma separated (default: 5 evenly spaced)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--size", default="1280x720")
    args = ap.parse_args()
    npz = args.npz.resolve()
    data = {k: v for k, v in np.load(npz, allow_pickle=False).items()}
    if args.render:
        find_ffmpeg()   # fail now, not after the whole render
    name = args.name or f"{npz.parent.name}_{npz.stem}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    count = len(data["p"])
    # A diverged rollout is not something to load: say so in the report, whichever frames would be sampled.
    bad = non_finite_frames(data)
    if bad:
        report = {"houdini": hou.applicationVersionString(), "npz": str(npz), "stored_frames": int(count),
                  "passed": False, "non_finite_frames": len(bad),
                  "error": f"non-finite positions or matrices in {len(bad)} of {count} stored frames (first: {bad[0]})"}
        (args.out_dir / f"{name}_houdini_check.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 1
    frames = [int(f) for f in args.frames.split(",")] if args.frames else \
        sorted(set(np.linspace(0, count - 1, 5).round().astype(int).tolist()))

    geo, apply, unpack = build_network(npz, data)
    rows = check_frames(data, apply, unpack, frames)
    outward = check_winding(apply)
    worst = float(np.max([r["max_error_m"] for r in rows]))   # np.max: Python's max() can skip a NaN
    report = {
        "houdini": hou.applicationVersionString(), "npz": str(npz), "pieces": int(len(data["names"])),
        "triangles": int(len(data["faces"])), "stored_frames": int(count), "fps": float(data["fps"]),
        "frames": rows, "max_error_m": worst, "tolerance_m": POSITION_TOL,
        "outward_normal_fraction": outward,
        "passed": bool(np.isfinite(worst) and worst <= POSITION_TOL and outward > 0.99),
    }
    hou.setFrame(1)
    if args.render:
        size = tuple(int(v) for v in args.size.split("x"))
        frames_dir = render(geo, data, args.out_dir, name, size)
        video = encode(frames_dir, args.out_dir / f"{name}.mp4", float(data["fps"]))
        report["video"] = video.name
        shutil.rmtree(frames_dir)
    hou.hipFile.save(str(args.out_dir / f"{name}.hip").replace("\\", "/"))
    (args.out_dir / f"{name}_houdini_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
