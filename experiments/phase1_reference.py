"""Phase 1: reference rollouts + residual-vs-time comparison (Newton, block descent, pseudo-node NeDO).

    python experiments/phase1_reference.py                       # everything in the config
    python experiments/phase1_reference.py --scenes stack5 --solvers newton,nedo_points
    python experiments/phase1_reference.py --summarize            # rebuild tables/plots from metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rodeo import metrics as M  # noqa: E402
from rodeo.abd.bodies import AffineBodies  # noqa: E402
from rodeo.abd.energy_orth import orth_residual  # noqa: E402
from rodeo.contact.nedo_bridge import ContactParams  # noqa: E402
from rodeo.io.export import save_rollout  # noqa: E402
from rodeo.scenes import pile, stack, wall  # noqa: E402
from rodeo.solvers import block_descent, newton  # noqa: E402
from rodeo.solvers.common import set_deterministic  # noqa: E402
from rodeo.solvers.problem import AbdParams, AbdProblem  # noqa: E402
from rodeo.solvers.simulate import simulate  # noqa: E402

SCENE_KINDS = {"drop": stack.box_drop, "stack": stack.box_stack, "wall": wall.brick_wall,
               "voronoi_pile": pile.voronoi_pile, "hull_pile": pile.hull_pile}


def build_scene(spec: dict, seed: int):
    spec = dict(spec)
    spec.pop("reference", None)
    kind = spec.pop("kind")
    if kind != "drop":
        spec.setdefault("seed", seed)
    return SCENE_KINDS[kind](**spec)


def make_solver(spec: dict, problem: AbdProblem, cfg: dict):
    """Returns (solve_step, kwargs, reset or None)."""
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "newton":
        return newton.solve_step, spec, None
    if kind == "block":
        return block_descent.solve_step, spec, None
    if kind == "nedo":
        from rodeo.nn.pseudo_node import PseudoNodeSolver, load_network
        net = load_network(REPO / cfg["weights"])
        opts = {k: spec.pop(k) for k in ("mode", "contact_edges", "length", "length_scale", "cap_scale") if k in spec}
        solver = PseudoNodeSolver(problem, net, **opts)
        return solver.solve_step, spec, solver.reset
    if kind == "gnn":
        from rodeo.nn.body_gnn import load_weights
        from rodeo.solvers.body_gnn import BodyGNNSolver
        network = load_weights(REPO / spec.pop("weights"))
        solver = BodyGNNSolver(problem, network, scale_by=spec.pop("scale_by", "world"),
                               inertial_start=spec.pop("inertial_start", True),
                               stretch=spec.pop("stretch", "coupled"))
        return solver.solve_step, spec, solver.reset
    if kind == "hybrid":   # HANDOFF Phase 2 fallback: network iterations, then block descent finishes the step
        from rodeo.nn.body_gnn import load_weights
        from rodeo.solvers.body_gnn import BodyGNNSolver
        network = load_weights(REPO / spec.pop("weights"))
        solver = BodyGNNSolver(problem, network, scale_by=spec.pop("scale_by", "world"),
                               inertial_start=spec.pop("inertial_start", True),
                               stretch=spec.pop("stretch", "coupled"))
        warm = int(spec.pop("network_iters"))
        clear_history = bool(spec.pop("clear_history", False))

        def solve(problem, q, *, max_iters=5, rel_tol=1.0e-6, **kw):
            q, log = solver.solve_step(problem, q, max_iters=warm)
            q, tail = block_descent.solve_step(problem, q, max_iters=max_iters, rel_tol=rel_tol, **kw)
            if clear_history:   # the finisher moved the state: the stored gradient and update no longer describe it
                solver.last_gradient.zero_()
                solver.last_update.zero_()
            offset = log.seconds[-1]
            log.residual += tail.residual[1:]
            log.seconds += [offset + s for s in tail.seconds[1:]]
            log.alpha_min += tail.alpha_min[1:]
            log.alpha_mean += tail.alpha_mean[1:]
            log.line_search += tail.line_search[1:]
            log.status = tail.status
            return q, log

        return solve, spec, solver.reset
    raise ValueError(kind)


def rollout_metrics(bodies, out, dt, meta, problem):
    q = out.q
    frames = len(q)
    faces, fb, vb = (t.cpu().numpy() for t in (bodies.faces, bodies.face_body, bodies.vertex_body))
    pen, miny = 0.0, np.inf
    for f in sorted(set(range(0, frames, 10)) | {frames - 1}):
        x = bodies.positions(q[f]).cpu().numpy()
        pen = max(pen, float(M.penetration_depths(x, faces, fb, vb).max()))
        miny = min(miny, float(x[:, 1].min()))
    speed = (q[1:, :, 0] - q[:-1, :, 0]).norm(dim=2) / dt                  # (S, B) COM speeds
    tail = speed[-max(1, int(0.5 / dt)):] if len(speed) else speed
    res = np.array(out.final_residual) / problem.force_scale
    m = {
        "status": out.status, "steps_done": frames - 1,
        "ms_per_step_mean": 1000 * float(np.mean(out.seconds)) if out.seconds else None,
        "ms_per_step_median": 1000 * float(np.median(out.seconds)) if out.seconds else None,
        "iterations_mean": float(np.mean(out.iterations)) if out.iterations else None,
        "iterations_max": int(np.max(out.iterations)) if out.iterations else None,
        "steps_not_converged": len(out.unconverged),          # left above the tolerance (a fixed-iteration solver: all)
        "residual_rel_median": float(np.median(res)) if len(res) else None,     # ‖∇E‖ / (g‖m‖) at step end
        "residual_rel_max": float(res.max()) if len(res) else None,
        "penetration_mm_max": 1000 * pen, "min_y_mm": 1000 * miny,
        "orth_max": float(torch.stack([orth_residual(q[f]).max() for f in range(frames)]).max()),
        "orth_final": float(orth_residual(q[-1]).max()),
        "creep_speed_max_last_0.5s": float(tail.max()) if len(tail) else None,
        "effective_fps": M.effective_fps(1000 * float(np.mean(out.seconds)), dt) if out.seconds else None,
    }
    top = meta.get("top_body")
    if top is not None:
        d = (q[-1, top, 0] - q[0, top, 0]).cpu().numpy()
        m["top_drift_xz_mm"] = 1000 * float(np.hypot(d[0], d[2]))
        m["top_drop_mm"] = -1000 * float(d[1])
    return m


def main(argv=None, default_config="configs/phase1_reference.yaml"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / default_config))
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--solvers", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--steps", type=int, default=None, help="override the config's step count (short probes)")
    ap.add_argument("--seed", type=int, default=None, help="override the config's seed")
    ap.add_argument("--deterministic", action="store_true",
                    help="bit-identical repeated runs (slower); see rodeo.solvers.common.set_deterministic")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.steps is not None:
        cfg["steps"] = args.steps
    out_root = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    out_root.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        from phase1_report import summarize
        summarize(out_root)
        return
    scenes = args.scenes.split(",") if args.scenes else list(cfg["scenes"])
    solvers = args.solvers.split(",") if args.solvers else list(cfg["solvers"])
    dt = 1.0 / cfg["fps"]
    set_deterministic(args.deterministic)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    gpu = torch.cuda.get_device_name(0)

    for scene in scenes:
        meshes, meta = build_scene(cfg["scenes"][scene], cfg["seed"])
        bodies, q0 = AffineBodies.from_meshes(meshes, density=float(cfg["density"]), device="cuda", dtype=torch.float64)
        params = AbdParams(dt=dt, gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]),
                           lagged_friction=bool(cfg["lagged_friction"]),
                           contact=ContactParams(**{k: float(v) for k, v in cfg["contact"].items()}))
        sdir = out_root / scene
        sdir.mkdir(exist_ok=True)
        mpath = sdir / "metrics.json"
        record = json.loads(mpath.read_text()) if mpath.exists() else {}
        record.update({"scene": scene, "bodies": bodies.num_bodies, "vertices": len(bodies.xbar),
                       "triangles": len(bodies.faces), "dt": dt, "steps": cfg["steps"], "gpu": gpu,
                       "contact": cfg["contact"], "kappa": float(cfg["kappa"]), "seed": cfg["seed"], "deterministic": args.deterministic})
        record.setdefault("rollouts", {})
        record.setdefault("traces", {})
        print(f"=== {scene}: {bodies.num_bodies} bodies, {len(bodies.xbar)} verts, {len(bodies.faces)} tris", flush=True)

        def stop_if(q):
            if float(orth_residual(q).max()) > 5.0:
                return "deformed (orth > 5)"
            if float(q[:, 0].abs().max()) > 100.0:
                return "flew away"
            return None

        reference_q = None
        for name in solvers:
            problem = AbdProblem(bodies, q0, params)
            solve, kw, reset = make_solver(cfg["solvers"][name], problem, cfg)
            t0 = time.perf_counter()
            try:
                out = simulate(problem, q0, cfg["steps"], solve, keep_logs_every=0, stop_if=stop_if, **kw)
                m = rollout_metrics(bodies, out, dt, meta, problem)
            except Exception as exc:  # a crashed solver is a result, not a reason to lose the others
                import traceback
                traceback.print_exc()
                record["rollouts"][name] = {"status": f"exception: {type(exc).__name__}: {exc}"[:300]}
                mpath.write_text(json.dumps(record, indent=1))
                continue
            m["wall_seconds"] = time.perf_counter() - t0
            m["settings"] = cfg["solvers"][name]
            record["rollouts"][name] = m
            npz = save_rollout(sdir / f"{name}.npz", bodies, out.q, dt, stride=cfg["save_stride"],
                               meta={"scene": scene, "solver": name})
            torch.save(out.q.cpu(), sdir / f"{name}_states.pt")
            if not args.no_video:
                from rodeo.io.render import render_npz
                render_npz(npz, title=f"{scene} / {name}  ({m['status']})")
            if name == "newton":
                reference_q = out.q
            print(f"  {name:12s} {m['status']:28s} ms/step={m['ms_per_step_mean']:.1f} iters={m['iterations_mean']:.1f} "
                  f"res={m['residual_rel_median']:.1e} pen={m['penetration_mm_max']:.3f}mm orth={m['orth_max']:.1e} "
                  f"creep={m['creep_speed_max_last_0.5s']:.4f}", flush=True)
            mpath.write_text(json.dumps(record, indent=1))

        # ---- residual-vs-time traces from identical states of the Newton rollout
        # (this run's, an earlier run's in this folder, or the scene's `reference:` folder of another experiment)
        states, complete = sdir / "newton_states.pt", str(record["rollouts"].get("newton", {}).get("status")) == "complete"
        borrowed = cfg["scenes"][scene].get("reference")
        if reference_q is None and not states.exists() and borrowed:
            states = REPO / borrowed / "newton_states.pt"
            complete = str(json.loads((REPO / borrowed / "metrics.json").read_text())["rollouts"]["newton"]["status"]) == "complete"
            record["reference"] = borrowed
        if reference_q is None and states.exists():
            reference_q = torch.load(states).cuda()
            assert reference_q.shape[1:] == q0.shape, f"{states}: states of another scene"
        if reference_q is not None and complete:
            for name in solvers:
                problem = AbdProblem(bodies, q0, params)
                solve, kw, reset = make_solver(cfg["solvers"][name], problem, cfg)
                kw = {**kw, "max_iters": cfg["trace"]["iterations"], "rel_tol": 0.0}
                traces = []
                for i, step in enumerate([cfg["trace"]["steps"][0]] + list(cfg["trace"]["steps"])):
                    if step >= len(reference_q) - 1:
                        continue
                    q = reference_q[step]
                    v = (q - reference_q[step - 1]) / dt if step > 0 else torch.zeros_like(q)
                    if reset:
                        reset()
                    problem.begin_step(q, v)
                    try:
                        _, log = solve(problem, q.clone(), **kw)
                    except Exception as exc:
                        print(f"  trace {name} step {step}: {type(exc).__name__}: {exc}"[:200])
                        continue
                    if i == 0:
                        continue  # warm-up (kernel compilation, cuDNN, allocator)
                    traces.append({"step": step, "residual": log.residual, "seconds": log.seconds,
                                   "alpha_min": log.alpha_min, "status": log.status})
                record["traces"][name] = {"force_scale": problem.force_scale, "runs": traces}
                mpath.write_text(json.dumps(record, indent=1))
            print("  traces done", flush=True)

    from phase1_report import summarize
    summarize(out_root)


if __name__ == "__main__":
    main()
