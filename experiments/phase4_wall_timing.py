"""Phase 4: cost of the Houdini wall before and after the inset fix, and repeatability (configs/phase4_wall_timing.yaml).

    python experiments/phase4_wall_timing.py [--config ...] [--out results/<date>_phase4_wall_timing] [--summarize]

Each run is one call of a checkout's `tools/houdini/solve_scene.py` on the same scene file, into
`<variant>/r<i>/rollout.npz` (+ `.json` with its metrics); a run whose metrics exist is not repeated. Variants
alternate run by run. The summary has the spread of each metric per variant and, for the --deterministic runs,
the largest difference between their rollouts (0 when identical).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]

METRICS = [("ms/step (mean)", "ms_per_step_mean", "{:.0f}"), ("ms/step (median)", "ms_per_step_median", "{:.0f}"),
           ("iterations (mean)", "iterations_mean", "{:.1f}"), ("iterations (max)", "iterations_max", "{:.0f}"),
           ("residual (median)", "residual_rel_median", "{:.1e}"), ("penetration mm", "penetration_mm_max", "{:.3f}"),
           ("broken", "broken", "{:.0f}"), ("triangles", "triangles", "{:.0f}")]


def run(checkout: Path, scene: Path, out: Path, deterministic: bool):
    meta = Path(str(out) + ".json")
    if meta.exists():
        return
    print(f"--- {out.relative_to(out.parents[2])}", flush=True)
    cmd = [sys.executable, str(checkout / "tools/houdini/solve_scene.py"), str(scene), str(out),
           "--config", str(checkout / "configs/phase4_houdini.yaml")] + (["--deterministic"] if deterministic else [])
    r = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if not meta.exists():   # failed before writing metrics: keep the error, the run counts as not complete
        meta.write_text(json.dumps({"status": f"exception (exit {r.returncode})", "stderr": r.stderr[-4000:]}, indent=1))


def spread(rows, key, fmt):
    v = np.array([r[key] for r in rows if isinstance(r.get(key), (int, float))], dtype=float)
    if not len(v):
        return ""
    return f"{fmt.format(v.mean())} ± {fmt.format(v.std())} ({fmt.format(v.min())} to {fmt.format(v.max())})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase4_wall_timing.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--summarize", action="store_true", help="tables from the runs on disk, no new runs")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    root.mkdir(parents=True, exist_ok=True)
    scene = (REPO / cfg["scene"]).resolve()
    variants = {k: dict(v, checkout=(REPO / v["checkout"]).resolve()) for k, v in cfg["variants"].items()}
    last = list(variants)[-1]
    plan = [(name, f"r{i}", False) for i in range(int(cfg["runs"])) for name in variants]
    plan += [(last, f"det{i}", True) for i in range(int(cfg.get("deterministic_runs", 0)))]
    if not args.summarize:
        for name, tag, det in plan:
            run(variants[name]["checkout"], scene, root / name / tag / "rollout.npz", det)

    def load(name, tag):
        p = root / name / tag / "rollout.npz.json"
        return json.loads(p.read_text()) if p.exists() else None

    text, record = [], {}
    gpu = None
    for name, v in variants.items():
        tags = [t for n, t, d in plan if n == name and not d]
        rows = {t: load(name, t) for t in tags}
        good = [r for r in rows.values() if r and r.get("status") == "complete"]
        gpu = gpu or next((r.get("gpu") for r in good), None)
        bad = {t: (r or {}).get("status", "missing") for t, r in rows.items() if not (r and r.get("status") == "complete")}
        text.append(f"### {name} ({v['commit']})\n\n{len(good)} of {len(rows)} runs complete"
                    + ("" if not bad else "; not complete: " + ", ".join(f"{t} ({s})" for t, s in bad.items())) + ".\n")
        text.append("| metric | runs |\n|---|---|")
        for label, key, fmt in METRICS:
            s = spread(good, key, fmt)
            if s:
                text.append(f"| {label} | {s} |")
        text.append("")
        record[name] = {"commit": v["commit"], "runs": rows}
    dets = [t for n, t, d in plan if d]
    if dets:
        files = [root / last / t / "rollout.npz" for t in dets]
        if all(f.exists() for f in files):
            data = [np.load(f) for f in files]
            diff = max(float(np.abs(d[k] - data[0][k]).max()) for d in data[1:] for k in ("p", "A"))
            rows = [load(last, t) for t in dets]
            text.append(f"### {last}, --deterministic\n\n{len(dets)} runs; largest difference between their rollouts "
                        f"(positions and deformation, every frame): {diff:.3g}. ms/step (mean): "
                        + ", ".join(f"{r['ms_per_step_mean']:.0f}" for r in rows if r and "ms_per_step_mean" in r) + "\n")
            record["deterministic"] = {"variant": last, "max_difference": diff, "runs": dict(zip(dets, rows))}
        else:
            text.append(f"### {last}, --deterministic\n\nnot all runs have a rollout: "
                        + ", ".join(f"{t} ({(load(last, t) or {}).get('status', 'missing')})" for t in dets) + "\n")
    head = (f"# {cfg.get('title', 'Houdini wall: before and after the inset fix')}\n\nmean ± standard deviation (smallest to largest). "
            f"Scene {cfg['scene']}; {cfg['runs']} runs per variant, alternating. GPU: {gpu}.\n\n")
    (root / "summary.md").write_text(head + "\n".join(text) + "\n", encoding="utf-8")
    (root / "metrics.json").write_text(json.dumps(record, indent=1, default=str))
    print(head + "\n".join(text))


if __name__ == "__main__":
    main()
