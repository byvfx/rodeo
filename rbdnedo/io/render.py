"""Quick offscreen mp4 of an exported rollout (pyvista + ffmpeg), one colour per body."""
from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pyvista as pv

from .export import world_points


def render_npz(npz_path, out_path=None, *, size=(960, 720), ground_y=0.0, fps=None, title=None) -> Path:
    data = np.load(npz_path, allow_pickle=False)
    out_path = Path(out_path or Path(npz_path).with_suffix(".mp4"))
    frames = len(data["p"])
    faces = data["faces"]
    cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
    pts = [world_points(data, f) for f in range(frames)]
    allp = np.concatenate(pts)
    lo, hi = allp.min(0), allp.max(0)
    centre, span = (lo + hi) / 2, float((hi - lo).max())
    mesh = pv.PolyData(pts[0].copy(), cells)
    rng = np.random.default_rng(0)
    palette = rng.uniform(0.35, 0.95, size=(len(data["names"]), 3))
    mesh.cell_data["rgb"] = (palette[data["vertex_body"][faces[:, 0]]] * 255).astype(np.uint8)
    plot = pv.Plotter(window_size=size, off_screen=True)
    plot.set_background("white")
    plot.add_mesh(mesh, scalars="rgb", rgb=True, show_edges=True, edge_color="#555555", line_width=0.5,
                  smooth_shading=False)
    if ground_y is not None:
        plot.add_mesh(pv.Plane(center=(centre[0], ground_y, centre[2]), direction=(0, 1, 0),
                               i_size=3 * span, j_size=3 * span), color="#d9d9d9")
    plot.camera_position = [tuple(centre + span * np.array([1.3, 0.7, 1.6])), tuple(centre), (0, 1, 0)]
    if title:
        plot.add_text(title, font_size=9, color="black")
    w, h = size
    proc = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(float(fps or data["fps"])), "-i", "-", "-pix_fmt", "yuv420p", str(out_path)],
        stdin=subprocess.PIPE)
    for f in range(frames):
        mesh.points[:] = pts[f]
        plot.render()
        proc.stdin.write(np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3]).tobytes())
    proc.stdin.close()
    proc.wait()
    plot.close()
    return out_path
