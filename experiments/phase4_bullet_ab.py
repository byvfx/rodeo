"""Phase 4: the glued wall in RODEO and in Houdini's Bullet solver (configs/phase4_bullet_ab.yaml).

    python experiments/phase4_bullet_ab.py --hython <hython.exe> [--config ...] [--out results/<date>_phase4_bullet_ab]
    python experiments/phase4_bullet_ab.py --out <dir> --summarize [--video]

Runs `tools/houdini/solve_scene.py` once per RODEO glue strength and `tools/houdini/solve_bullet.py` (in Houdini's
Python, from WSL) over Bullet's. A run whose metrics exist is not repeated. The summary measures both the same way, on
the scene's own pieces as Houdini shows them (RODEO solves slightly shrunk ones), and pairs the runs where the hit broke
about the same number of bonds. --video renders those pairs side by side.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def run_rodeo(cfg, out):
    def one(strength):
        target = out / "rodeo" / f"{strength:g}.npz"
        report = Path(f"{target}.json")
        if not report.exists():
            with open(f"{target}.log", "w") as log:
                subprocess.run([sys.executable, str(REPO / "tools/houdini/solve_scene.py"), str(REPO / cfg["scene"]), str(target),
                                "--config", str(REPO / cfg["rodeo"]["config"]), "--frames", str(cfg["frames"]),
                                "--set", f"glue.strength_per_area={strength}"], cwd=REPO, stdout=log, stderr=log)
        print(f"rodeo {strength:g}: {json.loads(report.read_text())['status'] if report.exists() else 'FAILED'}", flush=True)

    (out / "rodeo").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(int(cfg["rodeo"]["jobs"])) as pool:
        list(pool.map(one, cfg["rodeo"]["strength"]))


def run_bullet(cfg, out, hython):
    if not all((out / "bullet" / f"{s}_{k:g}.json").exists() for s in cfg["bullet"]["setups"] for k in cfg["bullet"]["strength"]):
        solve_bullet(REPO / cfg["scene"], out / "bullet", {**cfg["bullet"], "frames": cfg["frames"]}, hython)


def solve_bullet(scene, out, settings, hython):
    """Run `tools/houdini/solve_bullet.py` in Houdini's Python, from WSL."""
    windows = lambda p: subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    out.mkdir(parents=True, exist_ok=True)
    config = out.with_suffix(".json")
    config.write_text(json.dumps(settings))
    subprocess.run([hython, windows(REPO / "tools/houdini/solve_bullet.py"), windows(scene), windows(out),
                    "--config", windows(config)], cwd=REPO, check=True)


def world(scene, rollout, frame):
    """The scene's own vertices at a stored frame: x = p + A (x_rest − com_rest)."""
    b = scene["point_piece"]
    return rollout["p"][frame][b] + np.einsum("nij,nj->ni", rollout["A"][frame][b], scene["points"] - rollout["com_rest"][b])


def measure(scene, rollout, report, hit, device):
    from rodeo.metrics import penetration_depths
    names = [str(n) for n in rollout["names"]]
    assert names == [str(n) for n in scene["names"]]
    ball = names.index("ball")
    wall = np.arange(len(names)) != ball
    p, fps, frames = rollout["p"], float(rollout["fps"]), len(rollout["p"])
    face_body = scene["point_piece"][scene["triangles"][:, 0]]
    depth, below = [], []
    for f in range(frames):
        x = world(scene, rollout, f)
        depth.append(1000 * float(penetration_depths(x, scene["triangles"], face_body, scene["point_piece"], device=device).max()))
        below.append(1000 * max(0.0, -float(x[:, 1].min())))
    speed = np.linalg.norm(np.diff(p, axis=0), axis=-1) * fps
    travel = np.linalg.norm((p[-1] - p[0])[:, [0, 2]], axis=1)
    broken = report["broken_per_frame"]
    return {"broken_hit": broken[hit], "broken": broken[-1], "broken_per_frame": broken,
            "overlap_mm_max": max(depth), "overlap_mm_end": depth[-1], "overlap_mm": depth, "below_ground_mm_max": max(below),
            "ball_speed_after_hit": float((p[hit, ball] - p[hit - 1, ball])[2] * fps),
            "travel_m_median": float(np.median(travel[wall])), "travel_m_max": float(travel[wall].max()),
            "end_speed_max": float(speed[-6:].max()), "top_height_m_end": float(world(scene, rollout, frames - 1)[:, 1].max())}


def summarize(cfg, out, device="cuda:0"):
    load = lambda f: {k: v for k, v in np.load(f, allow_pickle=False).items()}  # noqa: E731
    scene = load(REPO / cfg["scene"])
    runs = {}
    for k in cfg["rodeo"]["strength"]:
        runs["rodeo", float(k)] = (out / "rodeo" / f"{k:g}.npz", out / "rodeo" / f"{k:g}.npz.json")
    for s in cfg["bullet"]["setups"]:
        for k in cfg["bullet"]["strength"]:
            runs[f"bullet {s}", float(k)] = (out / "bullet" / f"{s}_{k:g}.npz", out / "bullet" / f"{s}_{k:g}.json")
    rows = []
    for (solver, strength), (file, report) in runs.items():
        if not report.exists():
            print(f"missing: {report}")
            continue
        r = json.loads(report.read_text())
        row = {"solver": solver, "strength": strength, "status": r["status"], "file": str(file.relative_to(out)),
               "constraints": r["constraints"], **measure(scene, load(file), r, cfg["hit_frame"], device)}
        if solver == "rodeo":
            row["solved_overlap_mm_max"] = r["penetration_mm_max"]       # on the shapes it solves
            row["iterations_mean"], row["gpu"] = r["iterations_mean"], r["gpu"]
        else:
            row["seconds"], row["houdini"] = r["seconds"], r["houdini"]
        rows.append(row)
    pairs = []
    for row in [r for r in rows if r["solver"] == "rodeo"]:
        pair = {"rodeo": row["strength"]}
        for s in cfg["bullet"]["setups"]:
            near = min((r for r in rows if r["solver"] == f"bullet {s}"),
                       key=lambda r: abs(r["broken_hit"] - row["broken_hit"]), default=None)
            pair[s] = near["strength"] if near else None
        pairs.append(pair)
    (out / "metrics.json").write_text(json.dumps({"config": cfg, "runs": rows, "pairs": pairs}, indent=1))
    total = rows[0]["constraints"]
    lines = ["# The glued wall in RODEO and in Houdini's Bullet solver", "",
             f"{len(scene['names'])} pieces, {total} glue bonds, ball at 6 m/s, {cfg['frames']} frames at 24 fps. Measured on the pieces as "
             "Houdini shows them. Strength: Pa for RODEO, an impulse for Bullet. Hit: broken by frame "
             f"{cfg['hit_frame']} (0.25 s), before anything lands.", "",
             "| solver | strength | broken: hit | broken: end | largest overlap mm | overlap at the end mm | below ground mm "
             "| ball after the hit m/s | travel median / max m | fastest piece at the end m/s |", "|" + "---|" * 10]
    for r in rows:
        lines.append(f"| {r['solver']} | {r['strength']:g} | {r['broken_hit']} | {r['broken']} | {r['overlap_mm_max']:.1f} | "
                     f"{r['overlap_mm_end']:.1f} | {r['below_ground_mm_max']:.1f} | {r['ball_speed_after_hit']:.2f} | "
                     f"{r['travel_m_median']:.2f} / {r['travel_m_max']:.2f} | {r['end_speed_max']:.2f} |")
    lines += ["", "Nearest Bullet strength by bonds broken in the hit:", "", "| RODEO Pa | " + " | ".join(f"bullet {s}" for s in cfg["bullet"]["setups"])
              + " |", "|" + "---|" * (1 + len(cfg["bullet"]["setups"]))]
    lines += ["| " + " | ".join(f"{v:g}" if v is not None else "none" for v in p.values()) + " |" for p in pairs]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    plot(cfg, rows, out)
    return rows, pairs


def plot(cfg, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    solvers = ["rodeo"] + [f"bullet {s}" for s in cfg["bullet"]["setups"]]
    fig, axes = plt.subplots(1, len(solvers), figsize=(4.6 * len(solvers), 3.8), sharey=True)
    for ax, solver in zip(axes, solvers):
        mine = sorted((r for r in rows if r["solver"] == solver), key=lambda r: r["strength"])
        for key, label, style in (("broken_hit", "by the hit (0.25 s)", "o-"), ("broken", "at the end (2 s)", "s--")):
            ax.plot([r["strength"] for r in mine], [r[key] for r in mine], style, label=label)
        ax.set_xscale("log")
        ax.set_title(solver)
        ax.set_xlabel("glue strength [Pa]" if solver == "rodeo" else "glue strength (Bullet)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("bonds broken")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "broken.png", dpi=130)


def video(cfg, out, rodeo, setup, bullet):
    """RODEO and Bullet side by side, each at the given strength → `<out>/rodeo_<a>_vs_<setup>_<b>.mp4`."""
    scene = dict(np.load(REPO / cfg["scene"], allow_pickle=False).items())
    side_by_side(scene, [(f"RODEO, {rodeo:g} Pa", out / "rodeo" / f"{rodeo:g}.npz"),
                         (f"Bullet ({setup}), strength {bullet:g}", out / "bullet" / f"{setup}_{bullet:g}.npz")],
                 out / f"rodeo_{rodeo:g}_vs_{setup}_{bullet:g}.mp4", [(2.3, 1.5, 2.6), (0.0, 0.25, -0.2), (0, 1, 0)],
                 stills=(cfg["hit_frame"], 18, cfg["frames"]), dark="ball")


def side_by_side(scene, rollouts, path, camera, stills=(), dark=None, ground=True, ground_centre=(0, 0, 0), ground_size=8):
    """Half-speed video of `rollouts` [(label, .npz)] of one scene, next to each other; `stills`: frames kept as .png."""
    import imageio_ffmpeg
    import pyvista as pv
    data = [dict(np.load(f, allow_pickle=False).items()) for _, f in rollouts]
    faces, width = scene["triangles"], 800 * len(data) if len(data) < 3 else 640 * len(data)
    colour = (np.random.default_rng(0).uniform(0.35, 0.95, (len(scene["names"]), 3)) * 255).astype(np.uint8)
    if dark is not None:
        colour[[str(n) for n in scene["names"]].index(dark)] = (60, 60, 60)
    plotter = pv.Plotter(shape=(1, len(data)), window_size=(width, 720), off_screen=True, border=False)
    meshes = []
    for k, (label, _) in enumerate(rollouts):
        plotter.subplot(0, k)
        plotter.set_background("white")
        mesh = pv.PolyData(world(scene, data[k], 0), np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
        mesh.cell_data["rgb"] = colour[scene["point_piece"][faces[:, 0]]]
        plotter.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=False)
        if ground:
            plotter.add_mesh(pv.Plane(center=ground_centre, direction=(0, 1, 0), i_size=ground_size, j_size=ground_size), color="#d9d9d9")
        plotter.camera_position = camera
        plotter.add_text(label, font_size=12, color="black")
        meshes.append(mesh)
    encoder = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                "-s", f"{width}x720", "-r", str(float(scene["fps"]) / 2), "-i", "-", "-pix_fmt", "yuv420p", str(path)],
                               stdin=subprocess.PIPE)
    for f in range(min(len(d["p"]) for d in data)):
        for mesh, d in zip(meshes, data):
            mesh.points[:] = world(scene, d, f)
        plotter.render()
        image = np.ascontiguousarray(plotter.screenshot(return_img=True)[:, :, :3])
        encoder.stdin.write(image.tobytes())
        if f in stills:
            plotter.screenshot(str(path.with_name(f"{path.stem}_frame{f}.png")))
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    plotter.close()
    print(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase4_bullet_ab.yaml"))
    ap.add_argument("--out", default=str(REPO / f"results/{date.today()}_phase4_bullet_ab"))
    ap.add_argument("--hython", default=None, help="Houdini's hython.exe, as WSL sees it")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out).resolve()
    if not args.summarize:
        if args.hython:
            run_bullet(cfg, out, args.hython)
        run_rodeo(cfg, out)
    rows, pairs = summarize(cfg, out)
    print((out / "summary.md").read_text())
    if args.video:
        for pair in pairs:
            if pair["rodeo"] in (2.0e4, 8.0e4):
                video(cfg, out, pair["rodeo"], "default", pair["default"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
