"""Phase 4: the concrete tube at the post, RODEO against Houdini's Bullet solver (configs/phase4_tube_post.yaml).

    python experiments/phase4_tube_post.py --hython <hython.exe>     runs Bullet, writes <out>/bullet/<setup>_-1.npz
    python experiments/phase4_tube_post.py --summarize               speed and spin of the tube per frame; summary.md

The tube is every piece that moves. Its speed is that of the mean of its pieces' centres; its spin is the turn of the pieces'
frames between two stored frames, averaged over the pieces. No overlap is measured: RODEO solved shrunk pieces (inset 2.5 mm)
and Bullet pads its shapes, so neither touches the scene's own surfaces.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from phase4_bullet_ab import solve_bullet  # noqa: E402


def spin(A, fps):
    """Mean rotation rate (rad/s) of the pieces' frames between consecutive frames: A is (frames, pieces, 3, 3)."""
    rel = np.einsum("fpij,fpkj->fpik", A[1:], A[:-1])                    # A_f+1 A_f^T, about the same axis for a rigid tube
    cos = np.clip((np.trace(rel, axis1=2, axis2=3) - 1) / 2, -1, 1)
    return (np.arccos(cos) * fps).mean(1)


def tube_motion(scene, rollout):
    moving = np.asarray(scene["active"]) != 0
    p, A, fps = rollout["p"][:, moving], rollout["A"][:, moving], float(rollout["fps"])
    centre = p.mean(1)
    return {"speed": (np.linalg.norm(np.diff(centre, axis=0), axis=1) * fps).round(3).tolist(),
            "spin": spin(A, fps).round(2).tolist(), "travel_m": float(np.linalg.norm(centre[-1] - centre[0])),
            "spread_m_end": float(np.linalg.norm(p[-1] - centre[-1], axis=1).max())}


def summarize(cfg, out):
    from rodeo.io.scene import load_scene
    scene = load_scene(REPO / cfg["scene"])
    runs = {**{k: REPO / v for k, v in cfg["rodeo"].items()},
            **{f"bullet {s}": out / "bullet" / f"{s}_{cfg['bullet']['strength'][0]:g}.npz" for s in cfg["bullet"]["setups"]}}
    rows, lines = {}, ["# The concrete tube at the post: RODEO and Bullet", "",
                       "Tube speed (m/s) and spin (rad/s) per frame.", ""]
    for name, file in runs.items():
        if not file.exists():
            continue
        r = dict(np.load(file, allow_pickle=False).items())
        m = tube_motion(scene, r)
        report = file.with_suffix(".json") if file.with_suffix(".json").exists() else Path(f"{file}.json")
        if report.exists():
            m["broken"] = json.loads(report.read_text()).get("broken")
        rows[name] = m
        lines += [f"## {name}", "", f"travel {m['travel_m']:.2f} m, pieces up to {m['spread_m_end']:.2f} m from the centre at the end, "
                  f"broken {m.get('broken')}", "",
                  "| frame | " + " | ".join(str(f + 1) for f in range(len(m["speed"]))) + " |", "|---|" + "---|" * len(m["speed"]),
                  "| speed | " + " | ".join(f"{v:.1f}" for v in m["speed"]) + " |",
                  "| spin | " + " | ".join(f"{v:.1f}" for v in m["spin"]) + " |", ""]
    (out / "metrics.json").write_text(json.dumps({"config": cfg, "runs": rows}, indent=1))
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase4_tube_post.yaml"))
    ap.add_argument("--out", default=str(REPO / f"results/{date.today()}_phase4_tube_post"))
    ap.add_argument("--hython", default=None, help="Houdini's hython.exe, as WSL sees it")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    if args.hython:
        settings = {k: cfg["bullet"][k] for k in ("strength", "half_life", "propagation_rate", "parms", "setups")}
        settings["frames"] = cfg["frames"]
        solve_bullet(REPO / cfg["scene"], out / "bullet", settings, args.hython)
    if args.summarize:
        summarize(cfg, out)


if __name__ == "__main__":
    main()
