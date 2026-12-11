"""Phase 0.3 stiff-tet rigid probe (HANDOFF §7).

    python experiments/phase0_tet_probe.py sweep   [--only stack5] [--youngs 1e7] [--iters 10]
    python experiments/phase0_tet_probe.py one     --scene cube --young 1e7 --iters 10
    python experiments/phase0_tet_probe.py summarize

Outputs: results/<date>_phase0_tet_probe/<scene>_E<young>_it<iters>/{rollout.npz, metrics.jsonl,
result.json, metrics.json}, plus summary.csv / summary.md at the top level.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt_
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CONFIG = REPO / "configs" / "phase0_tet_probe.yaml"


def load_cfg():
    return yaml.safe_load(CONFIG.read_text())


def results_root(cfg, date=None) -> Path:
    date = date or dt_.date.today().isoformat()
    return REPO / "results" / f"{date}_{cfg['name']}"


def case_name(scene, young, iters) -> str:
    return f"{scene}_E{young:.0e}_it{iters}".replace("+0", "").replace("+", "")


# ---------------------------------------------------------------- one case

def run_one(cfg, root: Path, scene: str, young: float, iters: int):
    from rbdnedo.solvers import nedo_tet

    spec = cfg["scenes"][scene]
    out = root / case_name(scene, young, iters)
    plan_path = root / "plans" / f"{out.name}.yaml"
    nedo_tet.write_plan(plan_path, scene_params=spec["params"], young=young, iterations=iters,
                        duration=spec["duration"], dt=cfg["dt"], base=cfg["base"], render=spec.get("render"))
    error = None
    try:
        nedo_tet.run(plan_path, REPO / cfg["weights"], out)
    except Exception as e:  # recorded; NeDO still writes rollout.npz/result.json in its finally block
        error = f"{type(e).__name__}: {e}"
    analyze(cfg, out, scene, young, iters, error)


def analyze(cfg, out: Path, scene, young, iters, error=None):
    from rbdnedo import metrics as M
    from rbdnedo.solvers.nedo_tet import timing_from_metrics
    from rbdnedo.scenes.tet_probe import build

    spec = cfg["scenes"][scene]
    meta = build(spec["params"]).meta
    data = np.load(out / "rollout.npz")
    result = json.loads((out / "result.json").read_text())
    pos = data["positions"].astype(np.float64)
    vb = data["component_id"].astype(np.int64)
    faces = data["faces"]
    face_body = data["face_component_id"] if "face_component_id" in data else vb[faces[:, 0]]
    frame_dt = float(data["dt"])
    nb = int(vb.max()) + 1

    finite = np.isfinite(pos).all(axis=(1, 2))
    nf = int(np.argmin(finite)) if not finite.all() else len(pos)
    pos_ok = pos[:nf]
    row = {
        "scene": scene, "young": young, "iterations": iters, "dt": cfg["dt"],
        "bodies": nb, "verts": int(pos.shape[1]), "surface_tris": int(len(faces)),
        "tets_total": None, "gpu": _gpu_name(),
        "status": result["status"], "error": error or result.get("failure"),
        "steps": result["steps"], "total_steps": result["total_steps"],
        "wall_seconds": result["seconds"], "frames": int(len(pos)), "finite_frames": nf,
    }
    row.update(timing_from_metrics(out) if (out / "metrics.jsonl").exists() else {"ms_per_step": float("nan")})
    row["effective_fps"] = M.effective_fps(row["ms_per_step"], cfg["dt"]) if math.isfinite(row["ms_per_step"]) else float("nan")

    if nf >= 2:
        rig = M.rigidity_drift(pos_ok[0], pos_ok, vb)
        row["rigidity_orth_max"] = float(rig["orth_max"].max())
        row["rigidity_orth_final"] = float(rig["orth_max"][-1])
        row["nonaffine_rel_max"] = float(rig["nonaffine_rel_max"].max())
        row["nonaffine_rel_final"] = float(rig["nonaffine_rel_max"][-1])
        counter = M.IntersectionCounter(faces, face_body)
        inter = np.array([counter(p) for p in pos_ok])
        row["intersections_max"] = int(inter.max())
        row["frames_with_intersections"] = int((inter > 0).sum())
        row["ground_penetration_mm_max"] = float(max(0.0, -pos_ok[:, :, 1].min()) * 1000)
        row["creep_mps"] = M.creep(pos_ok, vb, frame_dt, window=2.0)
        cents = M.body_centroids(pos_ok, vb)
        row["max_body_speed_mps"] = float((np.linalg.norm(np.diff(cents, axis=0), axis=-1) / frame_dt).max())
        row["max_abs_coord_m"] = float(np.abs(pos_ok).max())
        if meta.get("top_body") is not None:
            top = meta["top_body"]
            row["stack_drift_m"] = M.stack_drift(pos_ok, vb, top)
            row["top_height_final_m"] = float(cents[-1, top, 1])
            row["top_height_expected_m"] = float(meta["rest_top_height"])
            row["top_sink_mm"] = 1000 * (meta["rest_top_height"] - row["top_height_final_m"])
    row["failure_mode"] = classify(row, spec)
    (out / "metrics.json").write_text(json.dumps(row, indent=2, default=float))
    print(json.dumps({k: row.get(k) for k in ("scene", "young", "iterations", "status", "failure_mode",
                                                "ms_per_step", "effective_fps", "rigidity_orth_max",
                                                "intersections_max", "stack_drift_m", "creep_mps")}, default=float),
          flush=True)


def classify(row, spec) -> str:
    if row["status"] != "complete":
        return "exception"
    if row["finite_frames"] < row["frames"]:
        return "nan"
    if row.get("max_abs_coord_m", 0) > 20 or row.get("max_body_speed_mps", 0) > 50:
        return "explosion"
    size = spec["params"].get("size", 0.1)
    if row.get("top_sink_mm") is not None and row["top_sink_mm"] > 500 * size:  # top fell > half a box
        return "collapse"
    if row.get("rigidity_orth_final", 0) > 0.1:
        return "deformed"  # >~5% residual strain at the end: not rigid
    if row.get("intersections_max", 0) > 0:
        return "intersecting"
    return "ok"


def _gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- sweep / summary

def sweep(cfg, root: Path, only=None, youngs=None, iters=None):
    root.mkdir(parents=True, exist_ok=True)
    scenes = only or list(cfg["scenes"])
    youngs = [float(y) for y in (youngs or cfg["youngs"])]  # PyYAML reads "1.0e5" as a string
    iters = [int(i) for i in (iters or cfg["iterations"])]
    log = root / "sweep.log"
    for scene in scenes:
        for it in iters:
            for young in youngs:
                out = root / case_name(scene, young, it)
                if (out / "metrics.json").exists():
                    continue
                if out.exists():
                    _quarantine(out)
                cmd = [sys.executable, __file__, "one", "--scene", scene, "--young", str(young),
                       "--iters", str(it), "--root", str(root)]
                t0 = time.time()
                try:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg["timeout_s"])
                    tail = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
                    status = f"exit={p.returncode}"
                except subprocess.TimeoutExpired:
                    tail, status = ["timeout"], "timeout"
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "metrics.json").write_text(json.dumps({
                        "scene": scene, "young": young, "iterations": it, "status": "timeout",
                        "failure_mode": "timeout", "timeout_s": cfg["timeout_s"]}))
                with log.open("a") as fh:
                    fh.write(f"{out.name} {status} {time.time() - t0:.1f}s {tail[0][:400]}\n")
                print(out.name, status, f"{time.time() - t0:.1f}s", flush=True)


def _quarantine(out: Path):
    """Move a partial case dir aside instead of deleting it."""
    dest = out.with_name(out.name + f".partial-{int(time.time())}")
    out.rename(dest)


COLUMNS = ["scene", "young", "iterations", "failure_mode", "ms_per_step", "effective_fps",
           "rigidity_orth_max", "rigidity_orth_final", "nonaffine_rel_max", "intersections_max",
           "frames_with_intersections", "ground_penetration_mm_max", "stack_drift_m", "top_sink_mm",
           "creep_mps", "max_body_speed_mps", "bodies", "verts", "surface_tris", "steps", "total_steps",
           "dt", "gpu", "error"]


def summarize(cfg, root: Path):
    rows = []
    for f in sorted(root.glob("*/metrics.json")):
        rows.append(json.loads(f.read_text()))
    order = {s: i for i, s in enumerate(cfg["scenes"])}
    rows.sort(key=lambda r: (order.get(r["scene"], 99), r["iterations"], r["young"]))
    with (root / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (root / "summary.json").write_text(json.dumps(rows, indent=1, default=float))
    print(f"{len(rows)} rows -> {root / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "one", "summarize", "analyze"])
    ap.add_argument("--scene")
    ap.add_argument("--young", type=float)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--youngs", nargs="*", type=float)
    ap.add_argument("--iters-list", nargs="*", type=int)
    args = ap.parse_args()
    cfg = load_cfg()
    root = args.root or results_root(cfg)
    if args.mode == "one":
        run_one(cfg, root, args.scene, args.young, args.iters)
    elif args.mode == "analyze":
        analyze(cfg, root / case_name(args.scene, args.young, args.iters), args.scene, args.young, args.iters)
    elif args.mode == "sweep":
        sweep(cfg, root, args.only, args.youngs, args.iters_list)
        summarize(cfg, root)
    else:
        summarize(cfg, root)


if __name__ == "__main__":
    main()
