"""Tune Newton's SolverVBD (compliant-ALM AVBD) into a fair block-descent baseline on the benchmark scenes.

Runs in the newton-neural env, on the scene builder and metrics of phase1_nedo_rigid.py:

    tools/wsl/nn_py.sh experiments/phase1_avbd_tune.py --stage diagnose
    tools/wsl/nn_py.sh experiments/phase1_avbd_tune.py --stage sweep
    tools/wsl/nn_py.sh experiments/phase1_avbd_tune.py --stage final --timing --videos
    tools/wsl/nn_py.sh experiments/phase1_avbd_tune.py --summarize

Each stage of configs/phase1_avbd_tune.yaml is a grid: scenes x variants x fps x iterations x repeats. One row
per run goes to results/<date>_phase1_avbd_tune/<stage>/metrics.json, and a table to <stage>/summary.md.
A stage resumes from its metrics.json: saved rows are kept, missing timings and videos are added, and saved rows
with other settings than the config, or from another GPU or other Newton/Warp/Torch versions, stop the run.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

import phase1_nedo_rigid as E  # noqa: E402
import newton  # noqa: E402
import warp as wp  # noqa: E402

REST_KINDS = {"stack", "wall"}
KEEP = ("status", "standing", "penetration_mm_max", "min_y_mm", "creep_speed_max_last_0.5s",
        "creep_speed_mean_last_0.5s", "max_displacement_mm", "max_rotation_deg", "top_drift_xz_mm", "top_drop_mm")


def scene_cfg(base: dict, variant: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["shape"].update(variant.get("shape", {}))
    return cfg


def fingerprint(settings: dict) -> str:
    """Identifies everything but (fps, iterations, repeat) that a saved row depends on, to guard resumed runs."""
    return hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


def build(base: dict, scene: str, cfg: dict):
    spec = dict(base["scenes"][scene])
    kind = spec.pop("kind")
    spec.pop("fps", None)
    spec.pop("steps", None)
    if kind not in ("drop", "nn_stack"):
        spec.setdefault("seed", base["seed"])
    if kind in REST_KINDS:
        spec["gap"] = 2.0 * float(cfg["shape"]["margin"]) + 0.0005
    meshes, meta = E.SCENE_KINDS[kind](**spec)
    return meshes, meta, kind


def summarize(out: Path):
    rows = json.loads((out / "metrics.json").read_text())["rows"]
    lines = ["| scene | variant | dt | iters | rep | status | standing | pen mm | creep max / mean m/s | "
             "top drift mm | top drop mm | max rot ° | max disp mm | ms/step |",
             "|---|---|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|"]
    f = lambda v, s: "–" if v is None else format(v, s)  # noqa: E731
    for r in sorted(rows, key=lambda r: (r["scene"], r["variant"], r["fps"], r["iterations"], r["repeat"])):
        if "max_displacement_mm" not in r:
            lines.append(f"| {r['scene']} | {r['variant']} | 1/{r['fps']} | {r['iterations']} | {r['repeat']} | "
                         f"{r['status']} |" + " |" * 8)
            continue
        lines.append(
            f"| {r['scene']} | {r['variant']} | 1/{r['fps']} | {r['iterations']} | {r['repeat']} | {r['status']} | "
            f"{'–' if r.get('standing') is None else ('yes' if r['standing'] else 'NO')} | "
            f"{f(r.get('penetration_mm_max'), '.3f')} | {f(r.get('creep_speed_max_last_0.5s'), '.4f')} / "
            f"{f(r.get('creep_speed_mean_last_0.5s'), '.4f')} | {f(r.get('top_drift_xz_mm'), '.2f')} | "
            f"{f(r.get('top_drop_mm'), '.2f')} | {f(r.get('max_rotation_deg'), '.1f')} | "
            f"{f(r.get('max_displacement_mm'), '.1f')} | "
            f"{f(r.get('ms_per_step'), '.2f')} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_avbd_tune.yaml"))
    ap.add_argument("--stage", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--videos", action="store_true", help="mp4 of repeat 0 of every run")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    tune = yaml.safe_load(Path(args.config).read_text())
    base = yaml.safe_load((REPO / tune["base"]).read_text())
    root = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{tune['name']}"
    stages = [args.stage] if args.stage else list(tune["stages"])
    if args.summarize:
        for stage in stages:
            if (root / stage / "metrics.json").exists():
                summarize(root / stage)
        return
    torch.manual_seed(base["seed"])
    np.random.seed(base["seed"])
    for stage in stages:
        grid = tune["stages"][stage]
        out = root / stage
        out.mkdir(parents=True, exist_ok=True)
        mpath = out / "metrics.json"
        record = json.loads(mpath.read_text()) if mpath.exists() else {"rows": []}
        env = {"gpu": torch.cuda.get_device_name(0), "newton": newton.__version__, "warp": wp.__version__,
               "torch": torch.__version__}
        run = {"seed": base["seed"], "density": base["density"], "seconds": tune["seconds"]}
        other = {k: record.get(k) for k, v in env.items() if record["rows"] and record.get(k) != v}
        if other:  # saved rows keep their numbers, so they must not be relabelled with this machine or these versions
            raise SystemExit(f"{mpath}: the saved rows come from another environment ({other}). Pass --out for a "
                             "new directory.")
        # rows written before the settings fingerprint existed are accepted if everything they did record matches
        legacy_run = {k: record.get(k) for k in run}
        legacy_up = record.get("grid", {}).get("newton_up", "y")
        migrated = False
        record.update({"stage": stage, "grid": grid, **env, **run})
        saved = {(r["scene"], r["variant"], r["fps"], r["iterations"], r["repeat"]): r for r in record["rows"]}
        for scene in grid["scenes"]:
            for vname, variant in grid["variants"].items():
                variant = variant or {}
                cfg = scene_cfg(base, variant)
                cfg["newton_up"] = grid.get("newton_up", "y")
                meshes, meta, kind = build(base, scene, cfg)
                spec = {**variant.get("solver", {"kind": "vbd"}), "pipeline": variant.get("pipeline", {}),
                        "options": variant.get("options", {})}
                settings = fingerprint({"scene": base["scenes"][scene], "seed": base["seed"],
                                        "density": base["density"], "seconds": tune["seconds"],
                                        "newton_up": cfg["newton_up"], "shape": cfg["shape"], "solver": spec})
                for fps in variant.get("fps", grid["fps"]):
                    dt, steps = 1.0 / fps, round(tune["seconds"] * fps)
                    for it in variant.get("iterations", grid["iterations"]):
                        for rep in range(grid.get("repeats", 1)):
                            key = (scene, vname, fps, it, rep)
                            row = saved.get(key)
                            if row is not None and "settings" not in row and legacy_run == run and all((
                                    row.get("shape") == cfg["shape"], row.get("pipeline") == spec["pipeline"],
                                    row.get("options") == spec["options"], row.get("solver", "vbd") == spec["kind"],
                                    row.get("newton_up", legacy_up) == cfg["newton_up"])):
                                row["settings"], migrated = settings, True
                            if row is not None and row.get("settings") != settings:
                                raise SystemExit(
                                    f"{mpath}: the saved row {key} was run with other settings (or by a version of "
                                    "this script that did not record them). Pass --out for a new directory, or "
                                    "delete this stage's metrics.json to run it again.")
                            npz = out / f"{scene}_{vname}_fps{fps}_it{it}.npz"
                            fresh = row is None
                            want_timing = args.timing and rep == 0 and (fresh or row.get("ms_per_step") is None)
                            want_video = args.videos and rep == 0 and not npz.with_suffix(".mp4").exists()
                            if not (fresh or want_timing or want_video):
                                continue
                            if fresh:
                                row = {"scene": scene, "variant": vname, "fps": fps, "iterations": it, "repeat": rep,
                                       "solver": spec["kind"], "newton_up": cfg["newton_up"], "settings": settings,
                                       "shape": cfg["shape"], "pipeline": spec["pipeline"],
                                       "options": spec["options"]}
                            try:
                                if fresh or want_video:
                                    model, geo = E.build_model(meshes, kind, cfg)
                                    t0 = time.perf_counter()
                                    q, _, status = E.rollout(E.make_solver(spec, model, it, probe=True), model, dt, steps)
                                    m, P, A = E.rollout_metrics(q, None, status, geo, meta, model, dt, cfg)
                                if fresh:
                                    row.update({"bodies": int(model.body_count), "triangles": len(geo["faces"])})
                                    row.update({k: m[k] for k in KEEP if k in m})
                                    row["wall_seconds"] = time.perf_counter() - t0
                                if want_timing:
                                    row["ms_per_step"], row["timing"] = E.time_stock(
                                        spec, E.build_model(meshes, kind, cfg)[0], it, dt, steps)
                                if want_video:
                                    E.save_npz(npz, P, A, geo, dt, max(1, round(fps / 60)), {"scene": scene, "run": vname})
                                    from rodeo.io.render import render_npz
                                    render_npz(npz, title=f"{scene} / {vname}, dt 1/{fps}, {it} iterations ({status})")
                                    if not fresh:  # unsettled runs do not repeat exactly: the video is a second
                                        row["video_from_rerun"] = True  # rollout, the saved metrics stay as they were
                            except Exception as exc:  # noqa: BLE001  a crashed run is a result
                                import traceback
                                traceback.print_exc()
                                row["status" if fresh else "rerun_error"] = f"exception: {type(exc).__name__}: {exc}"[:200]
                            if fresh:
                                record["rows"].append(row)
                                saved[key] = row
                            mpath.write_text(json.dumps(record, indent=1))
                            g = lambda k, s: "–" if row.get(k) is None else format(row[k], s)  # noqa: E731
                            print(f"{scene:9s} {vname:22s} 1/{fps:<4d} it{it:<3d} r{rep} {row['status']:22s} "
                                  f"stand={row.get('standing')} pen={g('penetration_mm_max', '.2f')} "
                                  f"creep={g('creep_speed_max_last_0.5s', '.4f')} drift={g('top_drift_xz_mm', '.1f')} "
                                  f"rot={g('max_rotation_deg', '.1f')} ms={g('ms_per_step', '.2f')}", flush=True)
        if migrated:
            mpath.write_text(json.dumps(record, indent=1))
        summarize(out)


if __name__ == "__main__":
    main()
