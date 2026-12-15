"""Phase 2: train the body network and evaluate it on the Phase 1 benchmark scenes.

    python experiments/phase2_train.py --run smoke                 # train (results/<date>_phase2_body_gnn/smoke)
    python experiments/phase2_train.py --run base --eval           # roll out weights.pt on every eval scene
    python experiments/phase2_train.py --run base --eval --scenes stack20 --iterations 10,20,30
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import date
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from phase1_reference import build_scene, rollout_metrics  # noqa: E402
from rodeo.abd.bodies import AffineBodies  # noqa: E402
from rodeo.abd.energy_orth import orth_residual  # noqa: E402
from rodeo.contact.nedo_bridge import ContactParams  # noqa: E402
from rodeo.io.export import save_rollout  # noqa: E402
from rodeo.nn.body_gnn import BodyGNN, BodyGNNConfig, load_weights  # noqa: E402
from rodeo.solvers.body_gnn import BodyGNNSolver  # noqa: E402
from rodeo.solvers.problem import AbdParams, AbdProblem  # noqa: E402
from rodeo.solvers.simulate import simulate  # noqa: E402
from rodeo.train.body_trainer import TrainConfig, train  # noqa: E402


def merged(cfg: dict, run: str) -> dict:
    out = copy.deepcopy(cfg)
    for section, values in (cfg["runs"][run] or {}).items():
        out[section].update(values)
    return out


def abd_params(cfg: dict) -> AbdParams:
    return AbdParams(dt=1.0 / cfg["fps"], gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]),
                     lagged_friction=bool(cfg["lagged_friction"]),
                     contact=ContactParams(**{k: float(v) for k, v in cfg["contact"].items()}))


def train_config(cfg: dict) -> TrainConfig:
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg["train"].items()}
    return TrainConfig(seed=int(cfg["seed"]), **values)


def stop_if(q):
    if float(orth_residual(q).max()) > 5.0:
        return "deformed (orth > 5)"
    if float(q[:, 0].abs().max()) > 100.0:
        return "flew away"
    return None


def evaluate(network: BodyGNN, cfg: dict, scenes: list[str], *, steps: int, iterations: int, scale_by: str,
             out_dir: Path | None = None, video: bool = False, tag: str = "gnn") -> dict:
    """Roll the network out on benchmark scenes with a fixed iteration budget. Returns metrics per scene."""
    params = abd_params(cfg)
    results = {}
    for scene in scenes:
        meshes, meta = build_scene(cfg["eval"]["scenes"][scene], int(cfg["seed"]))
        bodies, q0 = AffineBodies.from_meshes(meshes, density=float(cfg["density"]), device="cuda", dtype=torch.float64)
        problem = AbdProblem(bodies, q0, params)
        solver = BodyGNNSolver(problem, network, scale_by=scale_by)
        t0 = time.perf_counter()
        out = simulate(problem, q0, steps, solver.solve_step, keep_logs_every=0, stop_if=stop_if, max_iters=iterations)
        m = rollout_metrics(bodies, out, params.dt, meta, problem)
        m.update({"wall_seconds": time.perf_counter() - t0, "iterations": iterations, "bodies": bodies.num_bodies,
                  "triangles": len(bodies.faces), "dt": params.dt})
        results[scene] = m
        if out_dir is not None:
            npz = save_rollout(out_dir / f"{scene}_{tag}.npz", bodies, out.q, params.dt, stride=cfg["save_stride"],
                               meta={"scene": scene, "solver": tag})
            if video:
                from rodeo.io.render import render_npz
                render_npz(npz, title=f"{scene} / body network, {iterations} iterations  ({m['status']})")
        print(f"  {scene:9s} it={iterations:2d} {m['status']:22s} res={m['residual_rel_median']:.1e} "
              f"creep={m['creep_speed_max_last_0.5s']:.4f} m/s pen={m['penetration_mm_max']:.3f} mm "
              f"drift={m.get('top_drift_xz_mm', float('nan')):.2f} mm drop={m.get('top_drop_mm', float('nan')):.2f} mm "
              f"ms/step={m['ms_per_step_mean']:.1f}", flush=True)
    return results


def plot_training(out: Path) -> Path:
    """Training residual and the checkpoint rollouts over training, from the files a run leaves behind."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    log = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines() if line.strip()]
    checks = json.loads((out / "eval.json").read_text())
    step = np.array([r["step"] for r in log])
    residual = np.array([r["residual"] for r in log])
    width = 25
    median = np.array([np.median(residual[max(0, i - width):i + 1]) for i in range(len(residual))])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].semilogy(step, residual, color="0.8", lw=0.8, label="per log interval")
    axes[0].semilogy(step, median, color="C0", label=f"running median ({width + 1} intervals)")
    axes[0].set(title="training: residual at step end, mean over worlds", xlabel="training iteration",
                ylabel="‖∇E‖ / (g‖m‖)")
    axes[0].legend()
    for scene in checks[0]["scenes"]:
        x = [c["step"] for c in checks]
        axes[1].semilogy(x, [c["scenes"][scene]["residual_rel_median"] for c in checks], "o-", label=scene)
        axes[2].semilogy(x, [c["scenes"][scene]["top_drift_xz_mm"] for c in checks], "o-", label=scene)
    it, n = checks[0]["scenes"][scene]["iterations_max"], checks[0]["scenes"][scene]["steps_done"]
    axes[1].set(title=f"checkpoints: median residual ({it} iterations, {n} steps)", xlabel="training iteration")
    axes[2].set(title="checkpoints: sideways drift of the top box (mm)", xlabel="training iteration")
    for ax in axes[1:]:
        ax.legend()
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    path = out / "training.png"
    fig.savefig(path, dpi=110)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase2_body_gnn.yaml"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval", action="store_true", help="evaluate <out>/weights.pt instead of training")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--iterations", default=None, help="comma-separated iteration budgets for --eval")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--plot", action="store_true", help="write <out>/training.png from train.jsonl and eval.json")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run from <out>/weights.pt")
    args = ap.parse_args()

    base = yaml.safe_load(Path(args.config).read_text())
    cfg = merged(base, args.run)
    out = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}" / args.run
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    tcfg = train_config(cfg)

    if args.plot:
        plot_training(out)
        return

    if args.eval:
        network = load_weights(args.weights or out / "weights.pt")
        scenes = args.scenes.split(",") if args.scenes else list(cfg["eval"]["scenes"])
        budgets = [int(x) for x in args.iterations.split(",")] if args.iterations else [cfg["eval"]["iterations"]]
        record = {"run": args.run, "gpu": gpu, "weights": str(args.weights or out / "weights.pt"),
                  "network": cfg["network"], "contact": cfg["contact"], "kappa": cfg["kappa"], "seed": cfg["seed"],
                  "rollouts": {}}
        for iterations in budgets:
            record["rollouts"][f"it{iterations}"] = evaluate(
                network, cfg, scenes, steps=args.steps or cfg["eval"]["steps"], iterations=iterations,
                scale_by=tcfg.scale_by, out_dir=out, video=not args.no_video, tag=f"gnn_it{iterations}")
            (out / "metrics.json").write_text(json.dumps(record, indent=1))
        return

    torch.manual_seed(int(cfg["seed"]))
    network = BodyGNN(BodyGNNConfig(**cfg["network"])).cuda()
    (out / "config.json").write_text(json.dumps({**{k: v for k, v in cfg.items() if k != "runs"}, "run": args.run,
                                                 "gpu": gpu}, indent=1))
    history, start_step = [], 0
    if args.resume:
        payload = torch.load(out / "weights.pt", map_location="cuda", weights_only=True)
        network.load_state_dict(payload["network"])
        start_step = int(payload["step"])
        history = [h for h in json.loads((out / "eval.json").read_text()) if h["step"] <= start_step]
        lines = [x for x in (out / "train.jsonl").read_text().splitlines() if json.loads(x)["step"] <= start_step]
        (out / "train.jsonl").write_text("".join(x + "\n" for x in lines))

    def on_checkpoint(step: int):
        with torch.no_grad():
            m = evaluate(network, cfg, cfg["eval"]["checkpoint_scenes"], steps=cfg["eval"]["checkpoint_steps"],
                         iterations=cfg["eval"]["iterations"], scale_by=tcfg.scale_by)
        history.append({"step": step, "scenes": m})
        (out / "eval.json").write_text(json.dumps(history, indent=1))

    train(network, abd_params(cfg), tcfg, out, on_checkpoint=on_checkpoint, start_step=start_step)


if __name__ == "__main__":
    main()
