"""Phase 3: results across seeds, and across repeated runs of one seed (configs/phase3_variation.yaml).

    python experiments/phase3_variation.py [--config ...] [--cases a,b] [--deterministic] [--summarize]

Each run is one call of an existing experiment script with `--seed` and its own output folder
(`<case>/s<seed>_r<repeat>/`); a run whose metrics exist is not repeated. The summary has, per case, the spread
of the metrics over seeds and over repeats, and how far the bodies of repeated runs are apart at fixed times.
With --deterministic every run gets the experiment scripts' --deterministic switch: repeats must then be identical.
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
HERE = Path(__file__).resolve().parent

METRICS = [("ms/step", "ms_per_step_mean", "{:.0f}"), ("iterations", "iterations_mean", "{:.1f}"),
           ("residual (median)", "residual_rel_median", "{:.1e}"), ("residual (max)", "residual_rel_max", "{:.1e}"),
           ("penetration mm", "penetration_mm_max", "{:.3f}"), ("broken", "broken", "{:.0f}"),
           ("first break step", "first_break", "{:.0f}"), ("creep mm/s", "creep_mm_s", "{:.1f}"),
           ("top drift mm", "top_drift_xz_mm", "{:.2f}")]


def load(run: Path, case: dict):
    path = run / case["scene"] / "metrics.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    m = record["rollouts"].get(case["solver"])
    if m is None or "ms_per_step_mean" not in m:
        return {"status": (m or {}).get("status", "missing")}
    out = {key: m.get(key) for _, key, _ in METRICS}
    out.update(status=m["status"], bodies=record["bodies"], triangles=record["triangles"],
               deterministic=record.get("deterministic"),
               constraints=record.get("constraints", 0), gpu=record.get("gpu"),
               creep_mm_s=1000 * m["creep_speed_max_last_0.5s"])
    c = m.get("constraints")
    if c and record.get("constraints"):
        out.update(broken=c["broken_total"], first_break=c["first_break_step"])
    return out


def spread(rows, key, fmt):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return ""
    v = np.array(v, dtype=float)
    return f"{fmt.format(v.mean())} ± {fmt.format(v.std())} ({fmt.format(v.min())} to {fmt.format(v.max())})"


def apart(runs, case, times):
    """Distance between the bodies of each repeat and the first one at `times`: (median, max) over bodies, the
    largest over the repeats, in mm."""
    data = [np.load(r / case["scene"] / f"{case['solver']}.npz") for r in runs]
    out = []
    for t in times:
        f = int(round(t * float(data[0]["fps"])))
        if any(f >= len(d["p"]) for d in data):
            out.append(None)
            continue
        d = np.stack([np.linalg.norm(x["p"][f] - data[0]["p"][f], axis=1) for x in data[1:]]) * 1000
        out.append((float(np.median(d, axis=1).max()), float(d.max())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase3_variation.yaml"))
    ap.add_argument("--cases", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--summarize", action="store_true", help="tables from the runs on disk, no new runs")
    ap.add_argument("--deterministic", action="store_true", help="pass --deterministic to every run (slower)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    root.mkdir(parents=True, exist_ok=True)
    cases = args.cases.split(",") if args.cases else list(cfg["cases"])
    seeds, repeats, times = cfg["seeds"], int(cfg["repeats"]), cfg["times"]
    text, record = [], {}
    for name in cases:
        case = cfg["cases"][name]
        plan = [(seeds[0], r) for r in range(repeats)] + [(s, 0) for s in seeds[1:] if case.get("seeds", True)]
        for seed, rep in plan:
            run = root / name / f"s{seed}_r{rep}"
            if load(run, case) is None and not args.summarize:
                print(f"--- {name} seed {seed} repeat {rep}", flush=True)
                subprocess.run([sys.executable, str(HERE / case["script"]), "--config", str(REPO / case["config"]),
                                "--scenes", case["scene"], "--solvers", case["solver"], "--seed", str(seed),
                                "--no-video", "--out", str(run)] + (["--deterministic"] if args.deterministic else []),
                               check=False, stdout=subprocess.DEVNULL)
        done = {(s, r): load(root / name / f"s{s}_r{r}", case) for s, r in plan}
        done = {k: v for k, v in done.items() if v is not None}
        good = {k: v for k, v in done.items() if v.get("status") == "complete"}
        reps = [good[k] for k in good if k[0] == seeds[0]]
        per_seed = [good[k] for k in good if k[1] == 0]
        first = next(iter(good.values()), {})
        text.append(f"### {name}\n\n{case['scene']} / {case['solver']} ({case['config']}): {first.get('bodies')} bodies, "
                    f"{first.get('triangles')} triangles, {first.get('constraints')} constraints. "
                    f"{len(good)} of {len(plan)} runs complete"
                    + ("" if len(good) == len(done) else "; not complete: " + ", ".join(
                        f"s{k[0]}_r{k[1]} ({v.get('status')})" for k, v in done.items() if k not in good)) + ".\n")
        text.append(f"| metric | {len(reps)} runs of seed {seeds[0]} | {len(per_seed)} seeds |\n|---|---|---|")
        for label, key, fmt in METRICS:
            a, b = spread(reps, key, fmt), spread(per_seed, key, fmt) if case.get("seeds", True) else "—"
            if a or (b and b != "—"):
                text.append(f"| {label} | {a} | {b} |")
        rep_runs = [root / name / f"s{seeds[0]}_r{r}" for r in range(repeats) if (seeds[0], r) in good]
        gaps = apart(rep_runs, case, times) if len(rep_runs) > 1 else []
        if gaps:
            text.append(f"\nBodies of the repeated runs against the first, mm (median over bodies · largest; the worst repeat): "
                        + "; ".join(f"{t} s: {g[0]:.3g} · {g[1]:.3g}" for t, g in zip(times, gaps) if g) + "\n")
        record[name] = {"case": case, "runs": {f"s{k[0]}_r{k[1]}": v for k, v in done.items()}, "apart_mm": gaps,
                        "times": times}
    head = (f"# Seeds and run-to-run variation\n\nmean ± standard deviation (smallest to largest). Seeds: {seeds}; "
            f"{repeats} runs of seed {seeds[0]}. GPU: {next((r.get('gpu') for c in record.values() for r in c['runs'].values() if r.get('gpu')), None)}."
            f" --deterministic: {sorted({str(r.get('deterministic')) for c in record.values() for r in c['runs'].values() if 'deterministic' in r}) or None}.\n\n")
    (root / "summary.md").write_text(head + "\n".join(text) + "\n", encoding="utf-8")
    (root / "metrics.json").write_text(json.dumps(record, indent=1))
    print(head + "\n".join(text))


if __name__ == "__main__":
    main()
