"""Why do the reference solvers stall on a resting stack? Settle a stack, then at the start of the next
step: check the Hessian against finite differences of the gradient, and trace a plain Newton iteration
(full steps, no truncation, no line search) to see the local convergence rate.

    python experiments/phase1_stall_debug.py --count 5 --friction 0.6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rbdnedo.abd.bodies import AffineBodies  # noqa: E402
from rbdnedo.contact.nedo_bridge import ContactParams  # noqa: E402
from rbdnedo.scenes import stack  # noqa: E402
from rbdnedo.solvers import newton  # noqa: E402
from rbdnedo.solvers.problem import AbdParams, AbdProblem  # noqa: E402
from rbdnedo.solvers.simulate import simulate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--count", type=int, default=5)
ap.add_argument("--settle", type=int, default=40)
ap.add_argument("--stiffness", type=float, default=1e5)
ap.add_argument("--friction", type=float, default=0.6)
args = ap.parse_args()

meshes, _ = stack.box_stack(args.count)
bodies, q0 = AffineBodies.from_meshes(meshes, density=1000.0, device="cuda", dtype=torch.float64)
params = AbdParams(contact=ContactParams(stiffness=args.stiffness, friction=args.friction, query_radius=0.01))
problem = AbdProblem(bodies, q0, params)
out = simulate(problem, q0, args.settle, newton.solve_step, max_iters=30, rel_tol=1e-5)
q = out.q[-1]
problem.begin_step(q, problem.end_step(q))
g = problem.gradient(q)
n = q.numel()
print(f"friction={args.friction} force_scale={problem.force_scale:.3f} residual at step start={problem.residual(g):.4e}")

# 1) Hessian vs central differences of the gradient
diag, off_i, off_b = problem.hessian_blocks(q, psd=False)
H = newton.assemble_dense(diag, off_i, off_b)
eps = 1e-9
Hfd = torch.zeros_like(H)
for j in range(n):
    dq = torch.zeros(n, dtype=q.dtype, device=q.device)
    dq[j] = eps
    dq = dq.reshape(q.shape)
    Hfd[:, j] = (problem.gradient(q + dq) - problem.gradient(q - dq)).reshape(-1) / (2 * eps)
err = (H - Hfd).abs()
print(f"|H|max={H.abs().max():.3e} |H-Hfd|max={err.max():.3e} rel={err.max() / H.abs().max():.3e} "
      f"asym(Hfd)={(Hfd - Hfd.T).abs().max():.3e}")
kinds = ["p"] * 3 + ["a"] * 9
for name, rows in (("p", [i for i in range(n) if i % 12 < 3]), ("a", [i for i in range(n) if i % 12 >= 3])):
    for name2, cols in (("p", [i for i in range(n) if i % 12 < 3]), ("a", [i for i in range(n) if i % 12 >= 3])):
        sub = err[rows][:, cols]
        print(f"   block {name}{name2}: err={sub.max():.3e}  |H|={H[rows][:, cols].abs().max():.3e}")

# 2) plain Newton with the analytic Hessian and with the FD Jacobian
for label, use_fd in (("analytic GN Hessian", False), ("finite-difference Jacobian", True)):
    qq = q.clone()
    trace = []
    for it in range(8):
        gg = problem.gradient(qq)
        trace.append(problem.residual(gg))
        if use_fd:
            J = torch.zeros_like(H)
            for j in range(n):
                dq = torch.zeros(n, dtype=q.dtype, device=q.device)
                dq[j] = eps
                dq = dq.reshape(q.shape)
                J[:, j] = (problem.gradient(qq + dq) - problem.gradient(qq - dq)).reshape(-1) / (2 * eps)
            d = torch.linalg.solve(J, -gg.reshape(-1)).reshape(q.shape)
        else:
            d = newton.newton_direction(problem, qq, gg)
        qq = qq + d
    print(f"{label}: " + " ".join(f"{r:.2e}" for r in trace))
