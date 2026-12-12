"""Tables and residual plots for experiments/phase1_reference.py results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"newton": "#1f77b4", "block": "#ff7f0e", "nedo_points": "#2ca02c", "nedo_raw": "#d62728",
          "nedo_balanced": "#9467bd", "gnn": "#8c564b", "gnn_nostart": "#e377c2", "gnn_island": "#17becf",
          "gnn_island_nostart": "#bcbd22", "gnn_island_trained": "#2ca02c", "gnn_depth4_island": "#d62728", "gnn_big4_island": "#7f7f7f", "gnn_fresh4_island": "#ff7f0e"}
LABELS = {"newton": "Projected Newton", "block": "Block descent", "nedo_points": "NeDO zero-shot (frame points)",
          "nedo_raw": "NeDO zero-shot (raw q rows)", "nedo_balanced": "NeDO zero-shot (balanced frame points)", "gnn": "Body network",
          "gnn_nostart": "Body network, no start move", "gnn_island": "Body network, island scale",
          "gnn_island_nostart": "Body network, island scale, no start move",
          "gnn_island_trained": "Body network trained with island scale",
          "gnn_depth4_island": "Body network, 4 aggregation steps, island scale",
          "gnn_big4_island": "Body network, 4 steps, larger training scenes, island scale",
          "gnn_fresh4_island": "Body network, 4 steps, fresh training scenes, island scale"}


def _fmt(v, spec):
    return "–" if v is None else format(v, spec)


def summarize(root: Path):
    root = Path(root)
    records = [json.loads(p.read_text()) for p in sorted(root.glob("*/metrics.json"))]
    lines = ["| scene | bodies | tris | solver | status | ms/step | iters | residual (median, max) | pen mm | orth max | creep m/s | top drift mm |",
             "|---|---:|---:|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in records:
        for name, m in r.get("rollouts", {}).items():
            if "ms_per_step_mean" not in m:
                lines.append(f"| {r['scene']} | {r['bodies']} | {r['triangles']} | {name} | {m['status']} | | | | | | | |")
                continue
            lines.append(
                f"| {r['scene']} | {r['bodies']} | {r['triangles']} | {name} | {m['status']} | "
                f"{_fmt(m['ms_per_step_mean'], '.1f')} | {_fmt(m['iterations_mean'], '.1f')} | "
                f"{_fmt(m['residual_rel_median'], '.1e')}, {_fmt(m['residual_rel_max'], '.1e')} | "
                f"{_fmt(m['penetration_mm_max'], '.3f')} | {_fmt(m['orth_max'], '.1e')} | "
                f"{_fmt(m['creep_speed_max_last_0.5s'], '.4f')} | {_fmt(m.get('top_drift_xz_mm'), '.2f')} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for r in records:
        traces = r.get("traces", {})
        if not traces:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        for name, t in traces.items():
            runs = [u for u in t["runs"] if len(u["residual"]) > 1]
            if not runs:
                continue
            c = COLORS.get(name)
            scale = t["force_scale"]
            for u in runs:
                res = np.maximum(np.array(u["residual"]) / scale, 1e-16)
                axes[0].plot(1000 * np.array(u["seconds"]), res, color=c, alpha=0.18, lw=0.8)
                axes[1].plot(res, color=c, alpha=0.18, lw=0.8)
            n = max(len(u["residual"]) for u in runs)
            # median over runs, holding each run's last value once it has stopped
            res = np.array([np.pad(np.array(u["residual"]) / scale, (0, n - len(u["residual"])), mode="edge") for u in runs])
            sec = np.array([np.pad(1000 * np.array(u["seconds"]), (0, n - len(u["seconds"])), mode="edge") for u in runs])
            med = np.maximum(np.median(res, 0), 1e-16)
            axes[0].plot(np.median(sec, 0), med, color=c, lw=2, label=LABELS.get(name, name))
            axes[1].plot(med, color=c, lw=2, label=LABELS.get(name, name))
        for ax, xl in zip(axes, ("wall time in the step [ms]", "iteration")):
            ax.set_yscale("log")
            ax.set_xlabel(xl)
            ax.set_ylabel("residual ‖∇E‖ / (g‖m‖)")
            ax.grid(alpha=0.3, which="both")
        axes[0].set_xscale("log")
        axes[1].legend(fontsize=8)
        fig.suptitle(f"{r['scene']}: {r['bodies']} bodies, {r['triangles']} tris, dt = 1/{round(1 / r['dt'])} s, "
                     f"{r['gpu']} (thin: individual steps, thick: median)", fontsize=10)
        fig.tight_layout()
        fig.savefig(root / r["scene"] / "residual.png", dpi=130)
        plt.close(fig)
    print((root / "summary.md").read_text())
