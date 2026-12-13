"""Phase 2: what the body network does to bodies at rest, iteration by iteration, in its own rollouts.

    python experiments/phase2_rest.py
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1_reference import REPO, build_scene, make_solver, rollout_metrics  # noqa: E402

from rodeo.abd.bodies import AffineBodies  # noqa: E402
from rodeo.contact.nedo_bridge import ContactParams  # noqa: E402
from rodeo.io.export import save_rollout  # noqa: E402
from rodeo.solvers.problem import AbdParams, AbdProblem  # noqa: E402
from rodeo.solvers.simulate import simulate  # noqa: E402


def main():
    cfg = yaml.safe_load((REPO / "configs/phase2_rest.yaml").read_text())
    out_root = REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    out_root.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / cfg["fps"]
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    record = {"gpu": torch.cuda.get_device_name(0), "dt": dt, "steps": cfg["steps"], "seed": cfg["seed"],
              "tail_steps": cfg["tail_steps"], "scenes": {}}
    for scene, spec in cfg["scenes"].items():
        meshes, meta = build_scene(spec, cfg["seed"])
        bodies, q0 = AffineBodies.from_meshes(meshes, density=float(cfg["density"]), device="cuda", dtype=torch.float64)
        params = AbdParams(dt=dt, gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]),
                           lagged_friction=bool(cfg["lagged_friction"]),
                           contact=ContactParams(**{k: float(v) for k, v in cfg["contact"].items()}))
        entry = {"bodies": bodies.num_bodies, "triangles": len(bodies.faces), "runs": {}}
        for name, solver_spec in cfg["solvers"].items():
            runs = []
            for repeat in range(cfg["repeats"]):
                problem = AbdProblem(bodies, q0, params)
                solve, kw, _ = make_solver(solver_spec, problem, cfg)
                iters = kw["max_iters"]
                out = simulate(problem, q0, cfg["steps"], solve, keep_logs_every=1, **kw)
                m = rollout_metrics(bodies, out, dt, meta, problem)
                tail = [out.logs[s] for s in sorted(out.logs)[-cfg["tail_steps"]:]]
                curves = np.array([log.residual[: iters + 1] for log in tail]) / problem.force_scale   # (T, iters+1)
                argmin = curves.argmin(1)
                runs.append({
                    "status": m["status"], "residual_rel_median": m["residual_rel_median"],
                    "creep_mm_s": 1000 * m["creep_speed_max_last_0.5s"], "top_drift_xz_mm": m.get("top_drift_xz_mm"),
                    "penetration_mm_max": m["penetration_mm_max"], "ms_per_step_median": m["ms_per_step_median"],
                    "tail_curve_median": np.median(curves, 0).tolist(),      # residual per iteration, at rest
                    "tail_start_median": float(np.median(curves[:, 0])),
                    "tail_last_median": float(np.median(curves[:, -1])),
                    "tail_min_median": float(np.median(curves.min(1))),
                    "tail_share_last_above_start": float((curves[:, -1] > curves[:, 0]).mean()),
                    "tail_argmin_median": float(np.median(argmin)),
                    "tail_share_argmin_is_start": float((argmin == 0).mean()),
                })
                r = runs[-1]
                print(f"  {scene:8s} {name:5s} run {repeat}: res {r['residual_rel_median']:.1e} creep {r['creep_mm_s']:.1f} mm/s "
                      f"drift {r['top_drift_xz_mm'] if r['top_drift_xz_mm'] is None else round(r['top_drift_xz_mm'], 2)} mm | "
                      f"at rest: start {r['tail_start_median']:.1e} last {r['tail_last_median']:.1e} "
                      f"min {r['tail_min_median']:.1e} at it {r['tail_argmin_median']:.0f}; last > start in "
                      f"{100 * r['tail_share_last_above_start']:.0f} %, start is best in {100 * r['tail_share_argmin_is_start']:.0f} %",
                      flush=True)
                if repeat == 0:
                    (out_root / scene).mkdir(exist_ok=True)
                    save_rollout(out_root / scene / f"{name}.npz", bodies, out.q, dt, stride=cfg["save_stride"],
                                 meta={"scene": scene, "solver": name})
            entry["runs"][name] = runs
        record["scenes"][scene] = entry
        (out_root / "metrics.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
