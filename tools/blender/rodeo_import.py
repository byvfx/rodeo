"""Load a RODEO rollout (.npz) into Blender: one object per piece, keyed every frame.

    blender -b -P tools/blender/rodeo_import.py -- <rollout.npz> <out_dir> [--render] [--glb] [--blend]
            [--fit <other.npz>] [--title "text"] [--name <stem>] [--size 1280x720] [--samples 32]

In the Blender UI: open the Scripting tab, load this file, set ARGV at the bottom, Run Script.

What it does
  * builds one mesh object per piece (`piece0`, ...), coloured per piece, plus ground, sun and camera;
  * keys location and rotation on every stored frame (Blender frame 1 = stored frame 0, scene fps = file fps);
  * checks the result against the file at several frames and writes <name>_blender_check.json;
  * --render: EEVEE video <name>.mp4;  --glb: animated glTF (one animation for the whole scene), which is
    what Godot and Unreal import;  --blend: saves the scene.

Conventions
  * The file is y-up, Blender is z-up: (x, y, z) -> (x, -z, y). The glTF is written by rodeo/io/gltf.py
    straight from the file (y-up); Blender only contributes its camera and ground.
  * The file stores an affine matrix A per piece (rotation plus a small stretch from the ABD
    orthogonality penalty). Object keyframes and glTF hold rotation only, so A is replaced by its nearest
    rotation (polar decomposition). The check reports how far that moves a vertex (`stretch_dropped_m`).
  * --fit frames the camera on another rollout (for example the reference solver's), so the videos of
    several solvers of one scene line up.
"""
import argparse
import colorsys
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
RIGID_TOL = 2e-5   # metres; Blender meshes and keyframes are float32
REPO = Path(__file__).resolve().parents[2]


def load(path):
    return {k: v for k, v in np.load(path, allow_pickle=False).items()}


def nearest_rotation(A):
    U, _, Vt = np.linalg.svd(A)
    flip = np.linalg.det(U @ Vt) < 0
    U[flip, :, -1] *= -1
    return U @ Vt


def non_finite_frames(data):
    """Stored frames whose positions or matrices hold a NaN or an infinity (a diverged rollout)."""
    frames = len(data["p"])
    bad = ~(np.isfinite(data["p"]).reshape(frames, -1).all(1) & np.isfinite(data["A"]).reshape(frames, -1).all(1))
    return np.flatnonzero(bad).tolist()


def file_points(data, frame, matrices=None):
    """World positions (Blender axes) of every surface vertex at a stored frame."""
    vb = data["vertex_body"]
    rel = data["rest_points"] - data["com_rest"][vb]
    M = data["A"][frame] if matrices is None else matrices[frame]
    return (data["p"][frame][vb] + np.einsum("nij,nj->ni", M[vb], rel)) @ Y_UP_TO_Z_UP.T


def piece_colour(index):
    rng = np.random.default_rng(1000 + index)
    return colorsys.hsv_to_rgb(rng.uniform(), rng.uniform(0.5, 0.75), rng.uniform(0.75, 0.95))


def material(name, rgb, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    mat.diffuse_color = (*rgb, 1.0)
    return mat


def build_pieces(data, rotations):
    names = [str(n) for n in data["names"]]
    vb, faces = data["vertex_body"], data["faces"]
    face_body = vb[faces[:, 0]]
    frames = len(data["p"])
    location = data["p"] @ Y_UP_TO_Z_UP.T                                     # (S, B, 3)
    rotation = Y_UP_TO_Z_UP @ rotations @ Y_UP_TO_Z_UP.T                      # (S, B, 3, 3)
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    objects = []
    for b, name in enumerate(names):
        ids = np.flatnonzero(vb == b)
        remap = np.full(len(vb), -1)
        remap[ids] = np.arange(len(ids))
        local = (data["rest_points"][ids] - data["com_rest"][b]) @ Y_UP_TO_Z_UP.T
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(local.tolist(), [], remap[faces[face_body == b]].tolist())
        mesh.materials.append(material(name, piece_colour(b), 0.55))
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.rotation_mode = "QUATERNION"
        previous = None
        for f in range(frames):
            quat = Matrix(rotation[f, b].tolist()).to_quaternion()
            if previous is not None and quat.dot(previous) < 0:
                quat.negate()                                                   # keep the sign continuous
            previous = quat.copy()
            obj.location = location[f, b].tolist()
            obj.rotation_quaternion = quat
            obj.keyframe_insert("location", frame=f + 1)
            obj.keyframe_insert("rotation_quaternion", frame=f + 1)
        objects.append(obj)
    return objects


def mesh_points(obj):
    """The vertices Blender holds for an object (float32, object space), in the order they were given."""
    co = np.empty(3 * len(obj.data.vertices), np.float32)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def check(data, rotations, objects, frames):
    """Compare what Blender draws (its own mesh vertices through each object's world matrix) with the file."""
    scene = bpy.context.scene
    vb = data["vertex_body"]
    local = [mesh_points(obj) for obj in objects]
    rows = []
    for frame in frames:
        scene.frame_set(frame + 1)
        bpy.context.view_layer.update()
        exact, rigid = file_points(data, frame), file_points(data, frame, rotations)
        have = np.empty_like(exact)
        for b, obj in enumerate(objects):
            M = np.array(obj.matrix_world)
            have[vb == b] = local[b] @ M[:3, :3].T + M[:3, 3]
        rows.append({
            "frame": int(frame),
            "max_error_m": float(np.linalg.norm(have - rigid, axis=1).max()),
            "stretch_dropped_m": float(np.linalg.norm(rigid - exact, axis=1).max()),
            "max_displacement_m": float(np.linalg.norm(exact - file_points(data, 0), axis=1).max()),
        })
    return rows


def fit_camera(points, size, lens=50.0, sensor=36.0, margin=0.86):
    """Camera matrix that keeps every given point in view from a fixed direction."""
    out = np.array([1.0, -1.3, 0.75])
    z = out / np.linalg.norm(out)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    tan_h = 0.5 * sensor / lens
    tan_v = tan_h * size[1] / size[0]
    centre = 0.5 * (points.min(0) + points.max(0))

    def pull_back(rel):
        return float(np.max(rel @ z + np.maximum(np.abs(rel @ x) / (tan_h * margin),
                                                 np.abs(rel @ y) / (tan_v * margin))))
    for _ in range(8):   # near pieces look larger, so slide the target until the picture is centred
        rel = points - centre
        distance = pull_back(rel)
        depth = distance - rel @ z
        u, v = (rel @ x) / depth, (rel @ y) / depth
        centre = centre + distance * (0.5 * (u.min() + u.max()) * x + 0.5 * (v.min() + v.max()) * y)
    eye = centre + z * pull_back(points - centre)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, eye
    return Matrix(M.tolist())


def build_stage(points, size):
    scene = bpy.context.scene
    span = float((points.max(0) - points.min(0)).max())
    centre = 0.5 * (points.min(0) + points.max(0))
    mesh = bpy.data.meshes.new("ground")
    half = 40.0 * span
    mesh.from_pydata([(centre[0] - half, centre[1] - half, 0.0), (centre[0] + half, centre[1] - half, 0.0),
                      (centre[0] + half, centre[1] + half, 0.0), (centre[0] - half, centre[1] + half, 0.0)],
                     [], [(0, 1, 2, 3)])
    mesh.materials.append(material("ground", (0.62, 0.62, 0.60), 0.9))
    ground = bpy.data.objects.new("ground", mesh)
    scene.collection.objects.link(ground)

    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 2.4
    sun_data.angle = 0.06
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (np.radians(48.0), np.radians(8.0), np.radians(-32.0))
    scene.collection.objects.link(sun)

    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.9, 0.93, 1.0, 1.0)
    background.inputs["Strength"].default_value = 0.3
    scene.world = world

    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens, cam_data.sensor_width, cam_data.sensor_fit = 50.0, 36.0, "HORIZONTAL"
    cam_data.clip_start, cam_data.clip_end = 0.01, 1000.0
    camera = bpy.data.objects.new("camera", cam_data)
    camera.matrix_world = fit_camera(points, size)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return ground


def scene_rate(fps):
    """Blender's (fps, fps_base) for a rate that need not be whole: the scene plays at fps / fps_base."""
    whole = max(1, math.ceil(fps - 1e-9))
    return whole, whole / fps


def find_ffmpeg():
    """Path of ffmpeg, which turns the rendered frames into the video; without it --render cannot deliver."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found on PATH: --render needs it to write the video")
    return ffmpeg


def render(out_path, size, samples, fps, title, still=None):
    scene = bpy.context.scene
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.eevee.taa_render_samples = samples
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "PNG"
    if still is not None:
        scene.frame_set(still + 1)
        scene.render.filepath = str(out_path.with_suffix(".png"))
        bpy.ops.render.render(write_still=True)
        return out_path.with_suffix(".png")
    frames_dir = out_path.with_name(out_path.stem + "_frames")
    # A run that failed while encoding leaves its frames behind; a shorter rollout rendered over them would
    # get the old tail appended. Start from an empty folder.
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(frames_dir / "f_")
    bpy.ops.render.render(animation=True)
    ffmpeg = find_ffmpeg()
    command = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", "1",
               "-i", str(frames_dir / "f_%04d.png")]
    font = Path("C:/Windows/Fonts/segoeui.ttf")
    if title and font.exists():
        text = "".join(ch for ch in title if ch.isalnum() or ch in " .,-_/()+=")
        command += ["-vf", "drawtext=fontfile='C\\:/Windows/Fonts/segoeui.ttf':text='%s':x=28:y=22:"
                           "fontsize=%d:fontcolor=black@0.85" % (text, round(size[1] / 26))]
    # Encode to a side file and move it into place on success: a failed encode must neither leave a partial
    # video under the final name nor destroy the one from an earlier run.
    partial = out_path.with_name(out_path.stem + ".partial" + out_path.suffix)
    command += ["-pix_fmt", "yuv420p", "-crf", "18", str(partial)]
    try:
        subprocess.run(command, check=True)
    except BaseException:
        if partial.is_file():
            partial.unlink()
        raise
    partial.replace(out_path)
    shutil.rmtree(frames_dir)
    return out_path


def export_glb(path, data, rotations, frames):
    """Animated glTF (y-up, stored frame f at time f / fps) plus `<name>.expected.json`.

    The json holds each piece's position and rotation at a few frames in the file's own axes, which are
    also glTF's, so an importer (tools/godot) can check what it loaded without reading the .npz.
    """
    # Written by rodeo/io/gltf.py, not Blender's exporter: that one drops rotation channels whose
    # quaternion components stay within 1e-4, and with them the last 0.01 degrees of a settling brick.
    # The module is loaded by path because Blender's Python has no torch to import the package with.
    spec = importlib.util.spec_from_file_location("rodeo_gltf", REPO / "rodeo" / "io" / "gltf.py")
    gltf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gltf)
    to_file = Y_UP_TO_Z_UP.T                                 # Blender axes back to the file's
    cam = bpy.context.scene.camera
    world = np.array(cam.matrix_world)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = to_file @ world[:3, :3], to_file @ world[:3, 3]
    settings = bpy.context.scene.render
    aspect = settings.resolution_x / settings.resolution_y
    ground = bpy.data.objects["ground"]
    corners = np.array([v.co for v in ground.data.vertices]) @ to_file.T
    gltf.write_glb(
        path, data, colours=[piece_colour(b) for b in range(len(data["names"]))],
        camera={"matrix": matrix, "aspect": aspect,
                "yfov": 2.0 * np.arctan(0.5 * cam.data.sensor_width / cam.data.lens / aspect)},
        ground={"centre": (corners[:, 0].mean(), corners[:, 2].mean()), "y": 0.0,
                "half": 0.5 * float(np.ptp(corners[:, 0]))})
    frames = sorted(set(frames) | {f for f in (7, 23, 61, 97, 113) if f < len(data["p"])})
    expected = {
        "fps": float(data["fps"]), "stored_frames": int(len(data["p"])),
        "names": [str(n) for n in data["names"]], "frames": [int(f) for f in frames],
        "position": [data["p"][f].tolist() for f in frames],
        "rotation": [rotations[f].tolist() for f in frames],   # row-major, column-vector convention
    }
    path.with_suffix(".expected.json").write_text(json.dumps(expected))
    return path


def main(argv):
    ap = argparse.ArgumentParser(prog="rodeo_import.py")
    ap.add_argument("npz", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--fit", type=Path, default=None, help="rollout to frame the camera on (default: this one)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--glb", action="store_true")
    ap.add_argument("--blend", action="store_true")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--still", type=int, default=None, help="render this stored frame to <name>.png instead of a video")
    args = ap.parse_args(argv)
    npz = args.npz.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"{npz.parent.name}_{npz.stem}"
    size = tuple(int(v) for v in args.size.split("x"))

    if args.render and args.still is None:
        find_ffmpeg()   # fail now, not after the whole render

    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = load(npz)
    count = len(data["p"])
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = scene_rate(float(data["fps"]))
    scene.frame_start, scene.frame_end = 1, count
    scene.render.resolution_x, scene.render.resolution_y = size
    # A diverged rollout is not something to import: say so in the report instead of comparing NaNs, which
    # Python's max() and the <= test below would let through.
    bad = non_finite_frames(data)
    if bad:
        report = {"blender": bpy.app.version_string, "npz": str(npz), "stored_frames": int(count),
                  "passed": False, "non_finite_frames": len(bad),
                  "error": f"non-finite positions or matrices in {len(bad)} of {count} stored frames (first: {bad[0]})"}
        (out_dir / f"{name}_blender_check.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 1
    rotations = nearest_rotation(data["A"])
    objects = build_pieces(data, rotations)

    fit = data if args.fit is None else load(args.fit.resolve())
    # Every stored frame, not a sample: a piece thrown through the edge of the picture between two samples
    # would be cropped there. (A rollout framed on another one with --fit can still leave the picture.)
    points = np.concatenate([file_points(fit, f) for f in range(len(fit["p"]))])
    build_stage(points, size)

    frames = sorted(set(np.linspace(0, count - 1, 5).round().astype(int).tolist()))
    rows = check(data, rotations, objects, frames)
    # np.max, not max(): Python's max() skips a NaN that is not the first value.
    worst = float(np.max([r["max_error_m"] for r in rows]))
    stretch = float(np.max([r["stretch_dropped_m"] for r in rows]))
    finite = bool(np.isfinite(worst) and np.isfinite(stretch))
    report = {
        "blender": bpy.app.version_string, "npz": str(npz), "pieces": len(objects),
        "triangles": int(len(data["faces"])), "stored_frames": int(count), "fps": float(data["fps"]),
        "frames": rows, "max_error_m": worst if finite else None, "tolerance_m": RIGID_TOL,
        "stretch_dropped_m": stretch if finite else None,
        "passed": bool(finite and worst <= RIGID_TOL),
    }
    scene.frame_set(1)
    if args.glb:
        report["glb"] = export_glb(out_dir / f"{name}.glb", data, rotations, frames).name
    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / f"{name}.blend"))
        report["blend"] = f"{name}.blend"
    if args.render or args.still is not None:
        picture = render(out_dir / f"{name}.mp4", size, args.samples, float(data["fps"]), args.title,
                         still=args.still)
        report["still" if args.still is not None else "video"] = picture.name
    (out_dir / f"{name}_blender_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

if __name__ == "__main__":
    code = main(ARGV)
    if bpy.app.background:
        sys.exit(code)
