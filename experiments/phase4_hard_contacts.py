"""Phase 4: a tall stack, a heavy block on rubble, a loaded chain and large piles, in RODEO and in Houdini's Bullet solver.

    python experiments/phase4_hard_contacts.py --hython <hython.exe> [--scenes stack,rubble,chain] [--only bullet|rodeo]
    python experiments/phase4_hard_contacts.py --out <dir> --summarize [--video]

Settings: configs/phase4_hard_contacts.yaml. Writes <out>/<scene>/scene.npz, rodeo.npz and bullet/<setup>_1.npz with their
metrics; runs that exist are not repeated, and nothing runs side by side, so the solve times are real.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import trimesh
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from phase4_bullet_ab import side_by_side, solve_bullet, world  # noqa: E402
from rodeo.io.scene import load_scene, save_scene  # noqa: E402
from rodeo.scenes.pile import hull_pile  # noqa: E402
from rodeo.scenes.primitives import box, transform, yaw  # noqa: E402
from rodeo.scenes.stack import box_stack  # noqa: E402

BEST = {"stack": "bullet best", "rubble": "bullet 80 steps", "chain": "bullet best segments", "pile": "bullet best"}             # shown in the videos
CAMERAS = {"stack": [(3.2, 1.8, 3.6), (0.0, 0.9, 0.0), (0, 1, 0)], "rubble": [(1.5, 0.9, 1.7), (0.0, 0.2, 0.0), (0, 1, 0)],
           "chain": [(0.5, 0.75, 1.6), (0.0, 0.7, 0.0), (0, 1, 0)], "pile": [(3.0, 2.2, 3.4), (0.0, 0.25, 0.0), (0, 1, 0)]}


def scene_kind(name, cfg):
    """A scene's kind: its `kind` entry (several pile sizes), else its name."""
    return cfg["scenes"][name].get("kind", name)


def build(kind, cfg):
    """Scene arrays: meshes named piece0…, with the heavy / held / pushed piece set."""
    if kind == "pile":         # random convex hulls dropped in layers, as configs/phase4_scaling.yaml
        meshes, _ = hull_pile(cfg["pieces"], layers=cfg["layers"], max_edge=None)
        density, active, v = np.full(len(meshes), 1000.0), np.ones(len(meshes), int), np.zeros((len(meshes), 3))
    elif kind == "stack":
        meshes, _ = box_stack(20, max_edge=None)
        density, active, v = np.full(20, 1000.0), np.ones(20, int), np.zeros((20, 3))
    elif kind == "rubble":
        meshes, _ = hull_pile(cfg["pieces"], radius=0.06, layers=2, max_edge=None, pad=0.004, base_height=0.003)
        top = max(m[0][:, 1].max() for m in meshes)
        size = cfg["block"]["size"]
        meshes.append(transform(box(size), None, [0, top + cfg["block"]["gap"] + size[1] / 2, 0]))
        density, active, v = np.full(len(meshes), 1000.0), np.ones(len(meshes), int), np.zeros((len(meshes), 3))
        density[-1] = cfg["block"]["density"]
    else:
        n, ring = cfg["rings"], cfg["ring"]
        torus = trimesh.creation.torus(ring["major"], ring["minor"], major_sections=24, minor_sections=10)     # in the xy plane
        pitch = 2 * (ring["major"] - ring["minor"]) - ring["gap"]
        meshes = [transform((torus.vertices, torus.faces), yaw(90.0 * (i % 2)), [0, 1.15 - i * pitch, 0]) for i in range(n)]
        density, active, v = np.full(n, 1000.0), np.ones(n, int), np.zeros((n, 3))
        density[-1] *= cfg["heavy"]
        active[0] = 0
        v[-1] = (cfg["push"], 0, 0)
    offsets = np.cumsum([0] + [len(m[0]) for m in meshes])
    none = np.zeros(0)
    return dict(names=np.array([f"piece{i}" for i in range(len(meshes))]), points=np.concatenate([m[0] for m in meshes]),
                triangles=np.concatenate([m[1] + o for m, o in zip(meshes, offsets)]),
                point_piece=np.repeat(np.arange(len(meshes)), np.diff(offsets)), active=active, density=density, v=v,
                w=np.zeros_like(v), c_a=none.astype(int), c_b=none.astype(int), c_point=np.zeros((0, 3)),
                c_name=np.zeros(0, dtype="U1"), c_strength=none, c_area=none, fps=np.float64(24.0))


def ring_segments(scene, major, minor):
    """Each torus cut into its `major` convex segments (closed, disconnected): {points, triangles, point_piece}."""
    points, triangles, piece = [], [], []
    for b in range(len(scene["names"])):
        rest = scene["points"][scene["point_piece"] == b]
        centre = rest.mean(0)
        x = rest - centre
        axis = np.eye(3)[np.argmin(np.ptp(x, axis=0))]                          # the ring's own axis
        u = np.array([0.0, 1.0, 0.0])
        angle = np.arctan2(x @ np.cross(axis, u), x @ u)
        section = np.round(angle / (2 * np.pi / major)).astype(int) % major
        assert (np.bincount(section, minlength=major) == minor).all()
        for k in range(major):
            hull = trimesh.convex.convex_hull(rest[(section == k) | (section == (k + 1) % major)])
            triangles.append(hull.faces + sum(len(p) for p in points))
            points.append(np.asarray(hull.vertices))
            piece.append(np.full(len(hull.vertices), b))
    return {"points": np.concatenate(points), "triangles": np.concatenate(triangles), "point_piece": np.concatenate(piece)}


def bullet_setups(cfg, kind):
    """{setup: solver parameters (with `attribs`, and `segments` where the rings are cut into convex parts)}."""
    out = {}
    for name, parms in {**cfg["bullet"]["setups"], **cfg["bullet"].get(f"{kind}_setups", {})}.items():
        attribs = {} if kind != "chain" or name == "default" else cfg["bullet"]["segment_attribs" if parms.get("segments") else "chain_attribs"]
        out[name] = {**parms, "attribs": attribs}
    return out


def rodeo_setups(cfg, kind):
    """"rodeo" is the bridge as it comes (dense Newton), left out where the scene says `rodeo_default: false`."""
    default = {"rodeo": {}} if cfg["scenes"][kind].get("rodeo_default", True) else {}
    return {**default, **{f"rodeo {k}": v for k, v in cfg.get("rodeo_setups", {}).get(kind, {}).items()}}


def run(kind, cfg, out, hython, only):
    scene_cfg = cfg["scenes"][kind]
    folder = out / kind
    if not (folder / "scene.npz").exists():
        save_scene(folder / "scene.npz", **build(scene_kind(kind, cfg), scene_cfg))
    if only != "rodeo" and hython:
        settings = {k: cfg["bullet"][k] for k in ("strength", "half_life", "propagation_rate", "parms")}
        settings["frames"] = scene_cfg["frames"]
        settings["setups"] = {s: p for s, p in bullet_setups(cfg, kind).items() if not (folder / "bullet" / f"{s}_1.json").exists()}
        for parms in settings["setups"].values():
            if parms.pop("segments", False):
                np.savez_compressed(folder / "segments.npz", **ring_segments(load_scene(folder / "scene.npz"), 24, 10))
                parms["proxy"] = subprocess.run(["wslpath", "-w", str(folder / "segments.npz")], capture_output=True, text=True,
                                                check=True).stdout.strip()
        if settings["setups"]:
            solve_bullet(folder / "scene.npz", folder / "bullet", settings, hython)
    for name, changes in rodeo_setups(cfg, kind).items() if only != "bullet" else ():
        file = folder / f"{name}.npz"
        if Path(f"{file}.json").exists():
            continue
        edge = scene_cfg["max_edge"]
        settings = {"inset": 0, "max_edge": "null" if edge is None else edge, **changes}
        with open(folder / f"{name}.log", "w") as log:
            subprocess.run([sys.executable, str(REPO / "tools/houdini/solve_scene.py"), str(folder / "scene.npz"), str(file),
                            "--frames", str(scene_cfg["frames"]), *[a for k, v in settings.items() for a in ("--set", f"{k}={'null' if v is None else v}")]],
                           cwd=REPO, stdout=log, stderr=log)
        print(f"{kind} {name}: {(folder / f'{name}.log').read_text().strip().splitlines()[-1]}", flush=True)


def measure(kind, scene, rollout, device="cuda:0"):
    from rodeo.metrics import penetration_depths
    p, A, fps = rollout["p"], rollout["A"], float(rollout["fps"])
    face_body = scene["point_piece"][scene["triangles"][:, 0]]
    depth, below = [], []
    for f in range(0, len(p), 2):
        x = world(scene, rollout, f)
        depth.append(1000 * float(penetration_depths(x, scene["triangles"], face_body, scene["point_piece"], device=device).max()))
        below.append(1000 * max(0.0, -float(x[:, 1].min())))
    speed = np.linalg.norm(np.diff(p, axis=0), axis=-1) * fps
    m = {"overlap_mm_max": max(depth), "overlap_mm_end": depth[-1], "overlap_mm_median": float(np.median(depth)), "overlap_mm": depth,
         "below_ground_mm_max": max(below), "fastest_last_half_second": float(speed[-12:].max()), "fastest": float(speed.max())}
    if kind == "stack":
        m["top_drift_mm"] = 1000 * float(np.linalg.norm((p[-1, -1] - p[0, -1])[[0, 2]]))
        m["top_drop_mm"] = 1000 * float(p[0, -1, 1] - p[-1, -1, 1])
        m["stands"] = bool(m["top_drop_mm"] < 100)
    elif kind == "pile":
        m["thrown_over_1m"] = int((np.linalg.norm((p[-1] - p[0])[:, [0, 2]], axis=1) > 1.0).sum())
    elif kind == "rubble":
        corners = scene["points"][scene["point_piece"] == len(p[0]) - 1]
        m["block_bottom_mm"] = [1000 * float((p[f, -1] + (corners - rollout["com_rest"][-1]) @ A[f, -1].T)[:, 1].min()) for f in range(len(p))]
        m["thrown_over_1m"] = int((np.linalg.norm((p[-1] - p[0])[:, [0, 2]], axis=1) > 1.0).sum())
        m["block_tilt_deg"] = float(np.degrees(np.arccos(np.clip(A[-1, -1][1, 1], -1, 1))))
    else:
        apart = np.linalg.norm(np.diff(p, axis=1), axis=-1)                     # neighbouring ring centres
        ring = 2 * np.linalg.norm(scene["points"][scene["point_piece"] == 0] - rollout["com_rest"][0], axis=1).max()
        m["links_open"] = int((apart[-1] > ring).sum())
        m["centre_distance_mm_max"] = 1000 * float(apart.max())
        m["centre_distance_mm_end"] = (1000 * apart[-1]).round(2).tolist()
    return m


def summarize(cfg, out, video):
    rows, lines = [], ["# " + cfg.get("title", "Three hard contact scenes in RODEO and in Houdini's Bullet solver"), ""]
    for kind, scene_cfg in cfg["scenes"].items():
        folder = out / kind
        if not (folder / "scene.npz").exists():
            continue
        scene = load_scene(folder / "scene.npz")
        files = [(s, folder / f"{s}.npz", folder / f"{s}.npz.json") for s in rodeo_setups(cfg, kind)] + [
            (f"bullet {s}", folder / "bullet" / f"{s}_1.npz", folder / "bullet" / f"{s}_1.json") for s in bullet_setups(cfg, kind)]
        lines += [f"## {kind}", "", f"{len(scene['names'])} pieces, {scene_cfg['frames']} frames.", "",
                  "| solver | status | solve s | iterations a step | steps not converged | overlap max / median / end mm | below ground mm | fastest piece, last 0.5 s, m/s | scene |", "|" + "---|" * 9]
        for solver, file, report in files:
            if not report.exists():
                continue
            r = json.loads(report.read_text())
            m = measure(scene_kind(kind, cfg), scene, dict(np.load(file, allow_pickle=False).items()))
            seconds = r["seconds"] if "seconds" in r else r["ms_per_step_mean"] * r["steps_done"] / 1000
            rows.append({"scene": kind, "solver": solver, "status": r["status"], "seconds": seconds, **m,
                         **{k: r[k] for k in ("gpu", "ms_per_step_mean", "iterations_mean", "iterations_max", "residual_rel_median", "residual_rel_max", "steps_not_converged", "settings", "triangles", "houdini", "parms", "attribs") if k in r}})
            note = {"stack": lambda: f"{'stands' if m['stands'] else 'FELL'}, top drift {m['top_drift_mm']:.1f} mm",
                    "rubble": lambda: f"block ends {m['block_bottom_mm'][-1]:.0f} mm up, tilted {m['block_tilt_deg']:.0f}°; {m['thrown_over_1m']} pieces thrown over 1 m, fastest {m['fastest']:.1f} m/s",
                    "chain": lambda: f"{m['links_open']} links open, rings at most {m['centre_distance_mm_max']:.1f} mm apart",
                    "pile": lambda: f"fastest piece {m['fastest']:.1f} m/s; {m['thrown_over_1m']} pieces end over 1 m from where they started"}[scene_kind(kind, cfg)]()
            lines.append(f"| {solver} | {r['status']} | {seconds:.1f} | {r.get('iterations_mean', 0) or 0:.1f} | {r.get('steps_not_converged', '')} | {m['overlap_mm_max']:.2f} / {m['overlap_mm_median']:.2f} / {m['overlap_mm_end']:.2f} | "
                         f"{m['below_ground_mm_max']:.2f} | {m['fastest_last_half_second']:.4f} | {note} |")
        lines.append("")
        if video:
            have = [(s.replace("rodeo", "RODEO").replace("bullet", "Bullet"), f) for s, f, r in files if r.exists()]
            k = scene_kind(kind, cfg)
            have = [(s, f) for s, f in have if s in ("RODEO", "RODEO cg", "Bullet default", BEST[k].replace("bullet", "Bullet"))]
            side_by_side(scene, have, out / f"{kind}.mp4", CAMERAS[k], stills=(scene_cfg["frames"] // 4, scene_cfg["frames"]))
    (out / "metrics.json").write_text(json.dumps({"config": cfg, "runs": rows}, indent=1))
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase4_hard_contacts.yaml"))
    ap.add_argument("--out", default=str(REPO / f"results/{date.today()}_phase4_hard_contacts"))
    ap.add_argument("--hython", default=None, help="Houdini's hython.exe, as WSL sees it")
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--only", choices=["bullet", "rodeo"], default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.scenes:
        cfg["scenes"] = {k: cfg["scenes"][k] for k in args.scenes.split(",")}
    out = Path(args.out).resolve()
    if not args.summarize:
        for kind in cfg["scenes"]:
            run(kind, cfg, out, args.hython, args.only)
    summarize(cfg, out, args.video)


if __name__ == "__main__":
    main()
