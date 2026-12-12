"""Phase 2 diagnostics: the trained body network with and without its start move, with world and island scale.

    python experiments/phase2_start_scale.py --no-video            # rollouts, traces, table (benchmark loop)
    python experiments/phase2_start_scale.py --breakdown           # where the residual sits, per variant

The breakdown restarts each variant from states of the reference Newton rollout and records, after 0, 20 and
60 iterations: the residual, its force / torque / stretch parts, how few bodies carry it, and what the
truncation and the step scale did on the way.
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1_reference import REPO, build_scene, main, make_solver  # noqa: E402

from rodeo.abd.bodies import AffineBodies  # noqa: E402
from rodeo.contact.nedo_bridge import ContactParams  # noqa: E402
from rodeo.nn.rigid_basis import split_gradient  # noqa: E402
from rodeo.solvers.problem import AbdParams, AbdProblem  # noqa: E402

CONFIG = "configs/phase2_start_scale.yaml"


def parts(solver, q, g) -> dict:
    """Residual of one iterate: total, by part, and how concentrated it is over the bodies."""
    problem = solver.problem
    scale = problem.force_scale
    force, torque, stretch = split_gradient(q, g)
    per_body = g.reshape(len(g), -1).norm(dim=1)
    energy = torch.sort(per_body ** 2, descending=True).values
    share = torch.cumsum(energy, 0) / energy.sum().clamp_min(1e-300)
    st = solver.structure(q)
    worst = int(per_body.argmax())
    return {
        "residual": float(g.norm()) / scale,
        "force": float(force.norm()) / scale,
        "torque_over_radius": float((torque / solver.radius).norm()) / scale,
        "stretch_over_radius": float((stretch.reshape(len(g), -1) / solver.radius).norm()) / scale,
        "share_top1": float(share[0]), "share_top5": float(share[4]), "share_top5pct": float(share[len(g) // 20]),
        "bodies_for_90pct": int((share < 0.9).sum()) + 1,
        "residual_active": float(g[st.active].norm()) / scale,
        "residual_isolated": float(g[st.isolated].norm()) / scale,
        "worst_body": worst, "worst_body_active": bool(st.active[worst]), "worst_body_height": float(q[worst, 0, 1]),
    }


@torch.no_grad()
def breakdown(cfg: dict, out_root: Path, scenes: list[str], solvers: list[str]):
    dt = 1.0 / cfg["fps"]
    marks = sorted(cfg["breakdown"]["iterations"])
    for scene in scenes:
        spec = cfg["scenes"][scene]
        meshes, _ = build_scene(spec, cfg["seed"])
        bodies, q0 = AffineBodies.from_meshes(meshes, density=float(cfg["density"]), device="cuda", dtype=torch.float64)
        params = AbdParams(dt=dt, gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]),
                           lagged_friction=bool(cfg["lagged_friction"]),
                           contact=ContactParams(**{k: float(v) for k, v in cfg["contact"].items()}))
        reference = torch.load(REPO / spec["reference"] / "newton_states.pt").cuda()
        assert reference.shape[1:] == q0.shape
        record = {"scene": scene, "bodies": bodies.num_bodies, "triangles": len(bodies.faces), "dt": dt,
                  "gpu": torch.cuda.get_device_name(0), "reference": spec["reference"], "variants": {}}
        for name in solvers:
            problem = AbdProblem(bodies, q0, params)
            solve, _, _ = make_solver(cfg["solvers"][name], problem, cfg)
            solver = solve.__self__
            rows = []
            for step in cfg["breakdown"]["steps"]:
                q = reference[step]
                solver.reset()
                problem.begin_step(q, (q - reference[step - 1]) / dt)
                st = solver.structure(q)
                sizes = torch.bincount(st.segment[st.active], minlength=1)
                row = {"step": step, "active": int(st.active.sum()), "isolated": int(st.isolated.sum()),
                       "segments": int((sizes > 0).sum()), "largest_segment": int(sizes.max()),
                       "residual_before_start_move": float(problem.gradient(q).norm()) / problem.force_scale,
                       "at": {}}
                q = solver.start_step(q)
                g = problem.gradient(q)
                alphas, truncated = [], []
                for it in range(marks[-1] + 1):
                    if it in marks:
                        row["at"][str(it)] = parts(solver, q, g)
                        scale = solver.log_scale[st.active]
                        row["at"][str(it)].update({
                            "alpha_mean_so_far": float(np.mean(alphas)) if alphas else None,
                            "truncated_share_so_far": float(np.mean(truncated)) if truncated else None,
                            "scale_translation_median": float(scale[:, 0].exp().median()),
                            "scale_rotation_median": float(scale[:, 1].exp().median()),
                            "scale_at_cap_share": float((scale >= solver.max_log_scale - 1e-9).double().mean())})
                    if it == marks[-1]:
                        break
                    proposal = solver.propose(q, g)
                    q, alpha = problem.apply(q, proposal.dq)
                    solver.accept(proposal, alpha)
                    g = problem.gradient(q)
                    st = solver.structure(q)
                    alphas.append(float(alpha[st.active].mean()))
                    truncated.append(float((alpha[st.active] < 0.999).double().mean()))
                rows.append(row)
                a = row["at"]
                print(f"  {scene} {name:19s} step {step:3d}: before {row['residual_before_start_move']:.2e} | "
                      + " | ".join(f"it {k}: {v['residual']:.2e} (F {v['force']:.1e} T {v['torque_over_radius']:.1e} "
                                   f"S {v['stretch_over_radius']:.1e}; 90% in {v['bodies_for_90pct']})" for k, v in a.items())
                      + f" | segments {row['segments']}, largest {row['largest_segment']}", flush=True)
            record["variants"][name] = rows
        (out_root / scene).mkdir(parents=True, exist_ok=True)
        (out_root / scene / "breakdown.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    if "--breakdown" in sys.argv:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--breakdown", action="store_true")
        ap.add_argument("--scenes", default=None)
        ap.add_argument("--solvers", default=None)
        ap.add_argument("--out", default=None)
        args = ap.parse_args()
        cfg = yaml.safe_load((REPO / CONFIG).read_text())
        out = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        breakdown(cfg, out, args.scenes.split(",") if args.scenes else list(cfg["scenes"]),
                  args.solvers.split(",") if args.solvers else list(cfg["solvers"]))
    else:
        main(default_config=CONFIG)
