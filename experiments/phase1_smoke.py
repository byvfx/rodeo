"""Phase 1 smoke test: run a small ABD scene with a reference solver and print per-step health numbers.

    python experiments/phase1_smoke.py --scene drop --solver newton --steps 240
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rbdnedo import metrics as M  # noqa: E402
from rbdnedo.abd.bodies import AffineBodies  # noqa: E402
from rbdnedo.abd.energy_orth import orth_residual  # noqa: E402
from rbdnedo.contact.nedo_bridge import ContactParams  # noqa: E402
from rbdnedo.scenes import pile, stack, wall  # noqa: E402
from rbdnedo.solvers import block_descent, newton  # noqa: E402
from rbdnedo.solvers.problem import AbdParams, AbdProblem  # noqa: E402
from rbdnedo.solvers.simulate import simulate  # noqa: E402

SCENES = {
    "drop": lambda: stack.box_drop(),
    "stack5": lambda: stack.box_stack(5),
    "stack20": lambda: stack.box_stack(20),
    "pile50": lambda: pile.voronoi_pile(50),
    "wall": lambda: wall.brick_wall(6, 6),
}
SOLVERS = {"newton": newton.solve_step, "block": block_descent.solve_step}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="drop")
    ap.add_argument("--solver", default="newton")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--dt", type=float, default=1 / 120)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--stiffness", type=float, default=1e5)
    ap.add_argument("--radius", type=float, default=0.002)
    ap.add_argument("--query-radius", type=float, default=0.01)
    ap.add_argument("--kappa", type=float, default=1e8)
    ap.add_argument("--friction", type=float, default=0.6)
    ap.add_argument("--every", type=int, default=20)
    args = ap.parse_args()

    meshes, meta = SCENES[args.scene]()
    bodies, q0 = AffineBodies.from_meshes(meshes, density=1000.0, device="cuda", dtype=torch.float64)
    params = AbdParams(dt=args.dt, kappa=args.kappa, contact=ContactParams(
        radius=args.radius, stiffness=args.stiffness, friction=args.friction, query_radius=args.query_radius))
    problem = AbdProblem(bodies, q0, params)
    faces = bodies.faces.cpu().numpy()
    fb = bodies.face_body.cpu().numpy()
    vb = bodies.vertex_body.cpu().numpy()
    print(f"scene={args.scene} bodies={bodies.num_bodies} verts={len(vb)} tris={len(faces)} "
          f"solver={args.solver} dt={args.dt:.5f} k={args.stiffness:g} kappa={args.kappa:g}")

    def on_step(step, q, log):
        if step % args.every and step != args.steps - 1:
            return
        x = bodies.positions(q).cpu().numpy()
        depth = M.penetration_depths(x, faces, fb, vb).max() * 1000
        speed = float((problem.end_step(q)[:, 0]).norm(dim=1).max())
        print(f"step {step:4d} t={step * args.dt:5.2f}s iters={len(log.residual) - 1:3d} {log.status:9s} "
              f"rel={log.relative[-1]:.1e} res={log.residual[-1]:.2e} ms={1000 * log.seconds[-1]:7.1f} "
              f"amin={min(log.alpha_min):.2f} ls={min(log.line_search):.3f} "
              f"orth={float(orth_residual(q).max()):.1e} miny={x[:, 1].min() * 1000:7.3f}mm pen={depth:.3f}mm "
              f"top_y={float(q[-1, 0, 1]):.4f} vmax={speed:.3f}", flush=True)

    out = simulate(problem, q0, args.steps, SOLVERS[args.solver], on_step=on_step,
                   max_iters=args.iters, rel_tol=args.tol)
    print("status", out.status, "mean ms/step", round(1000 * float(np.mean(out.seconds)), 2),
          "mean iters", round(float(np.mean(out.iterations)), 1), "counters", problem.counters)


if __name__ == "__main__":
    main()
