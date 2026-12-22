"""A box stack written straight against Newton, to check SolverVBD (AVBD) on resting stacks without our scene code.

    tools/wsl/nn_py.sh experiments/phase1_avbd_minimal_stack.py [--cases a,b]

Cases come from `minimal` in configs/phase1_avbd_tune.yaml. Z-up, ground plane, `count` boxes of 10 cm and 1 kg, each
starting 2 x margin + 0.5 mm above the one below. Writes results/<date>_phase1_avbd_tune/minimal/{metrics.json,
summary.md, drift.png}; with --cases, to minimal_subset/ instead.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import newton  # noqa: E402
import warp as wp  # noqa: E402
from newton.solvers import SolverVBD  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SECONDS, MU, DENSITY, HALF, GAP = 2.0, 0.6, 1000.0, 0.05, 0.005


def run(case: dict, seed: int):
    rng = np.random.default_rng(seed)
    builder = newton.ModelBuilder()
    builder.rigid_gap = GAP
    sc = newton.ModelBuilder.ShapeConfig()
    sc.ke, sc.kd, sc.mu, sc.margin, sc.density = float(case["ke"]), 0.0, MU, float(case["margin"]), DENSITY
    builder.add_ground_plane(cfg=sc)
    rest = 2.0 * sc.margin + 0.0005
    quat = Rotation.from_euler("z", case["yaw_deg"], degrees=True).as_quat()
    jitter = 1e-3 * case["jitter_mm"]
    for i in range(case["count"]):
        dx, dy = rng.uniform(-jitter, jitter, 2)
        pos = wp.vec3(dx, dy, rest + HALF + i * (2 * HALF + rest))
        body = builder.add_body(xform=wp.transform(pos, wp.quat(*quat)))
        builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=sc)
    builder.color()
    model = builder.finalize()
    pipeline = newton.CollisionPipeline(model, **({"contact_matching": case["matching"]} if case["matching"] else {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        solver = SolverVBD(model, iterations=case["iterations"], collision_pipeline=pipeline, **case["options"])
    s0, s1, control = model.state(), model.state(), model.control()
    q0 = s0.body_q.numpy().copy()
    dt, steps = 1.0 / case["fps"], round(SECONDS * case["fps"])
    drift, speed, status = [], [], "complete"
    for step in range(steps):
        s0.clear_forces()
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
        q = s0.body_q.numpy()
        if not np.isfinite(q).all() or np.abs(q[:, :3]).max() > 100.0:
            status = f"blew up at step {step + 1}"
            break
        drift.append(float(np.hypot(*(q[-1, :2] - q0[-1, :2]))))
        speed.append(float(np.linalg.norm(s0.body_qd.numpy()[:, :3], axis=1).max()))
    tail = speed[-round(0.5 * case["fps"]):]
    row = {"status": status, "bodies": int(model.body_count), "dt": dt, "steps": len(drift)}
    if status == "complete":
        rot = (Rotation.from_quat(q[:, 3:7]) * Rotation.from_quat(q0[:, 3:7]).inv()).magnitude()
        row.update({"top_drift_mm": 1000 * drift[-1], "top_drop_mm": -1000 * float(q[-1, 2] - q0[-1, 2]),
                    "max_rotation_deg": float(np.degrees(rot).max()), "max_speed_last_0.5s": max(tail)})
        # resting: the top box has moved sideways by less than 5 mm, nothing has turned 1 degree, nothing still moves
        row["rests"] = bool(row["top_drift_mm"] < 5 and row["max_rotation_deg"] < 1 and max(tail) < 0.01)
    return row, np.arange(1, len(drift) + 1) * dt, np.array(drift)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_avbd_tune.yaml"))
    ap.add_argument("--cases", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    base = yaml.safe_load((REPO / cfg["base"]).read_text())
    spec = cfg["minimal"]
    names = args.cases.split(",") if args.cases else list(spec["cases"])
    # a filtered run gets its own folder, so it cannot overwrite the full run's tables and plot
    out = REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}" / ("minimal_subset" if args.cases else "minimal")
    out.mkdir(parents=True, exist_ok=True)
    wp.config.quiet = True
    rows, curves = [], {}
    for name in names:
        case = {**spec["defaults"], **(spec["cases"][name] or {})}
        case["ke"] = float(case["ke"])  # PyYAML reads 1.0e5 as a string
        t0 = time.perf_counter()
        try:
            row, t, drift = run(case, base["seed"])
        except Exception as exc:  # noqa: BLE001  a case a Newton version cannot run is a result (1.9 dropped the
            row, t, drift = {"status": f"error: {type(exc).__name__}: {exc}"}, np.zeros(0), np.zeros(0)  # legacy path)
        row = {"case": name, **{k: case[k] for k in ("count", "fps", "iterations", "ke", "margin", "jitter_mm",
                                                        "yaw_deg", "matching", "options")}, **row,
               "wall_seconds": time.perf_counter() - t0}
        rows.append(row)
        curves[name] = (t, drift)
        print(f"{name:32s} {row['status']:22s} rests={row.get('rests')} drift={row.get('top_drift_mm', float('nan')):9.1f} mm "
              f"drop={row.get('top_drop_mm', float('nan')):8.1f} mm rot={row.get('max_rotation_deg', float('nan')):6.1f} "
              f"speed={row.get('max_speed_last_0.5s', float('nan')):.4f} m/s", flush=True)
    record = {"gpu": wp.get_device("cuda:0").name, "seed": base["seed"], "seconds": SECONDS, "mu": MU,
              "density": DENSITY, "box_m": 2 * HALF, "detection_gap_m": GAP, "newton": newton.__version__,
              "warp": wp.__version__, "rows": rows}
    (out / "metrics.json").write_text(json.dumps(record, indent=1))
    lines = ["| case | boxes | dt | iters | ke | rests | top drift mm | top drop mm | max rot ° | max speed last 0.5 s, m/s |",
             "|---|---:|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in rows:
        head = f"| {r['case']} | {r['count']} | 1/{r['fps']} | {r['iterations']} | {r['ke']:.0e} | "
        if r["status"] != "complete":
            lines.append(head + f"{r['status']} |" + " |" * 4)
            continue
        lines.append(head + f"{'yes' if r['rests'] else 'NO'} | {r['top_drift_mm']:.1f} | {r['top_drop_mm']:.1f} | "
                     f"{r['max_rotation_deg']:.1f} | {r['max_speed_last_0.5s']:.4f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, (t, drift) in curves.items():
        if len(t):
            ax.semilogy(t, np.maximum(1000 * drift, 1e-3), label=name, lw=1.2)
    ax.axhline(5.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("sideways drift of the top box [mm]")
    ax.set_title("Newton SolverVBD on a resting box stack (dotted: 5 mm)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "drift.png", dpi=130)


if __name__ == "__main__":
    main()
