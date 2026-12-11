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


def case_name(scene, young, iters, variant=None) -> str:
    name = f"{scene}_E{young:.0e}_it{iters}".replace("+0", "").replace("+", "")
    return f"{name}_{variant}" if variant else name


def merged_base(cfg, variant=None) -> dict:
    """cfg['base'] with cfg['variants'][variant] deep-merged on top (one level of nesting)."""
    base = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg["base"].items()}
    for key, value in ((cfg.get("variants") or {}).get(variant) or {}).items():
        if isinstance(value, dict):
            base[key] = {**base.get(key, {}), **value}
        else:
            base[key] = value
    return base


# ---------------------------------------------------------------- one case

def run_one(cfg, root: Path, scene: str, young: float, iters: int, variant=None):
    from rbdnedo.solvers import nedo_tet

    spec = cfg["scenes"][scene]
    out = root / case_name(scene, young, iters, variant)
    plan_path = root / "plans" / f"{out.name}.yaml"
    base = merged_base(cfg, variant)
    if "ground_side" in spec:  # per-scene override (the pile needs a big ground)
        base["ground_side"] = spec["ground_side"]
    nedo_tet.write_plan(plan_path, scene_params=spec["params"], young=young, iterations=iters,
                        duration=spec["duration"], dt=cfg["dt"], base=base, render=spec.get("render"))
    error = None
    try:
        nedo_tet.run(plan_path, REPO / cfg["weights"], out)
    except Exception as e:  # recorded; NeDO still writes rollout.npz/result.json in its finally block
        error = f"{type(e).__name__}: {e}"
    analyze(cfg, out, scene, young, iters, error, variant)


def analyze(cfg, out: Path, scene, young, iters, error=None, variant=None):
    from rbdnedo import metrics as M
    from rbdnedo.solvers.nedo_tet import timing_from_metrics
    from rbdnedo.scenes.tet_probe import build

    spec = cfg["scenes"][scene]
    ts = build(spec["params"])  # deterministic: same vertex order as the rollout (NeDO un-permutes on save)
    meta = ts.meta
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
        "scene": scene, "young": young, "iterations": iters, "variant": variant or "", "dt": cfg["dt"],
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
        masses = M.vertex_masses(ts.rest, ts.tets, cfg["base"]["material"]["density"])
        energy = M.mechanical_energy(pos_ok, masses, frame_dt)
        row["energy_ratio_max"] = float(energy[1:].max() / energy[0])
        row["energy_ratio_final"] = float(energy[-1] / energy[0])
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
    size = spec["params"].get("size", 0.1)
    if row.get("top_sink_mm") is not None and row["top_sink_mm"] > 500 * size:
        # Checked before "explosion": a toppled tower drops boxes off the 3 m ground, so they fall forever.
        return "collapse"
    if row.get("max_abs_coord_m", 0) > 20 or row.get("max_body_speed_mps", 0) > 50:
        return "explosion"
    if row.get("energy_ratio_max", 0) > ENERGY_TOL:
        return "energy_gain"  # bodies end up with more (potential+kinetic) energy than they started with
    size = spec["params"].get("size", 0.1)
    if row.get("top_sink_mm") is not None and row["top_sink_mm"] > 500 * size:  # top fell > half a box
        return "collapse"
    if row.get("rigidity_orth_final", 0) > 0.1:
        return "deformed"  # >~5% residual strain at the end: not rigid
    if row.get("intersections_max", 0) > 0:
        # Tri-tri pairs also fire for surfaces pressed to exactly zero gap. Split on real overlap depth
        # (winding-number test, experiments/phase1_penetration_audit.py) when it has been measured.
        if row.get("penetration_mm_max") is not None and row["penetration_mm_max"] < 1e-3:
            return "touching"
        return "intersecting"
    if row.get("creep_mps", 0) > CREEP_TOL:
        return "creeping"   # should be at rest over the last 2 s
    if row.get("stack_drift_m") is not None and spec["params"].get("kind") == "stack" \
            and row["stack_drift_m"] > DRIFT_TOL:
        return "drifting"
    return "ok"


ENERGY_TOL = 1.05  # max E(t)/E(0), E = gravitational + kinetic
CREEP_TOL = 0.01   # m/s mean body speed over the last 2 s
DRIFT_TOL = 0.01   # m horizontal top-box drift for a resting stack


def _gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- sweep / summary

def sweep(cfg, root: Path, only=None, youngs=None, iters=None, variant=None):
    root.mkdir(parents=True, exist_ok=True)
    scenes = only or list(cfg["scenes"])
    youngs = [float(y) for y in (youngs or cfg["youngs"])]  # PyYAML reads "1.0e5" as a string
    iters = [int(i) for i in (iters or cfg["iterations"])]
    log = root / "sweep.log"
    for scene in scenes:
        for it in iters:
            for young in youngs:
                out = root / case_name(scene, young, it, variant)
                if (out / "metrics.json").exists():
                    continue
                if out.exists():
                    _quarantine(out)
                cmd = [sys.executable, __file__, "one", "--scene", scene, "--young", str(young),
                       "--iters", str(it), "--root", str(root)] + (["--variant", variant] if variant else [])
                t0 = time.time()
                try:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg["timeout_s"])
                    tail = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
                    status = f"exit={p.returncode}"
                except subprocess.TimeoutExpired:
                    tail, status = ["timeout"], "timeout"
                    out.mkdir(parents=True, exist_ok=True)
                    (out / "metrics.json").write_text(json.dumps({
                        "scene": scene, "young": young, "iterations": it, "variant": variant or "",
                        "status": "timeout",
                        "failure_mode": "timeout", "timeout_s": cfg["timeout_s"]}))
                with log.open("a") as fh:
                    fh.write(f"{out.name} {status} {time.time() - t0:.1f}s {tail[0][:400]}\n")
                print(out.name, status, f"{time.time() - t0:.1f}s", flush=True)


def _quarantine(out: Path):
    """Move a partial case dir aside instead of deleting it."""
    dest = out.with_name(out.name + f".partial-{int(time.time())}")
    out.rename(dest)


COLUMNS = ["scene", "variant", "young", "iterations", "failure_mode", "ms_per_step", "effective_fps",
           "rigidity_orth_max", "rigidity_orth_final", "nonaffine_rel_max", "intersections_max",
           "frames_with_intersections", "ground_penetration_mm_max", "stack_drift_m", "top_sink_mm",
           "creep_mps", "max_body_speed_mps", "bodies", "verts", "surface_tris", "steps", "total_steps",
           "dt", "gpu", "error"]


def summarize(cfg, root: Path):
    rows = []
    for f in sorted(root.glob("*/metrics.json")):
        row = json.loads(f.read_text())
        if row.get("failure_mode") != "timeout":
            row["failure_mode"] = classify(row, cfg["scenes"][row["scene"]])  # same rule for every row
        rows.append(row)
    order = {s: i for i, s in enumerate(cfg["scenes"])}
    rows.sort(key=lambda r: (r.get("variant", ""), order.get(r["scene"], 99), r["iterations"], r["young"]))
    with (root / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (root / "summary.json").write_text(json.dumps(rows, indent=1, default=float))
    print(f"{len(rows)} rows -> {root / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "one", "summarize", "analyze", "reanalyze"])
    ap.add_argument("--scene")
    ap.add_argument("--young", type=float)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--youngs", nargs="*", type=float)
    ap.add_argument("--iters-list", nargs="*", type=int)
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    root = args.root or results_root(cfg)
    if args.mode == "one":
        run_one(cfg, root, args.scene, args.young, args.iters, args.variant)
    elif args.mode == "analyze":
        analyze(cfg, root / case_name(args.scene, args.young, args.iters, args.variant), args.scene, args.young,
                args.iters, variant=args.variant)
    elif args.mode == "reanalyze":  # recompute metrics.json for every finished case
        for f in sorted(root.glob("*/metrics.json")):
            old = json.loads(f.read_text())
            if old.get("failure_mode") == "timeout" or not (f.parent / "rollout.npz").exists():
                continue
            analyze(cfg, f.parent, old["scene"], old["young"], old["iterations"], old.get("error"),
                    old.get("variant") or None)
        summarize(cfg, root)
    elif args.mode == "sweep":
        sweep(cfg, root, args.only, args.youngs, args.iters_list, args.variant)
        summarize(cfg, root)
    else:
        summarize(cfg, root)


if __name__ == "__main__":
    main()
