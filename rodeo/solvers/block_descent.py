"""Block descent over bodies (VBD-style): per-body 12×12 solves with graph colouring.

One iteration = one gradient + one block-Hessian evaluation, then a coloured block Gauss–Seidel sweep
on the local quadratic model:  d_b = −H_bb⁻¹ (g_b + Σ_{a≠b} H_ba d_a), bodies of one colour solved as a
batch (they share no contact, so their blocks decouple). The summed step then goes through the same
body-level truncation and merit check as Newton.

Difference from full AVBD (Giles et al. 2025): no augmented-Lagrangian dual update / stiffness
ramping. AL would change the objective (hard constraints instead of NeDO's penalty), and the Phase 1
comparison needs every solver to minimize the *same* incremental potential. See EXPERIMENTS.md.
"""
from __future__ import annotations

import torch

from .common import SolveLog, coupled_groups, globalized_update, now
from .problem import AbdProblem


def greedy_coloring(num_bodies: int, off_index: torch.Tensor) -> list[torch.Tensor]:
    """Colour the contact graph so that no two bodies in contact share a colour."""
    device = off_index.device
    if len(off_index) == 0:
        return [torch.arange(num_bodies, device=device)]
    edges = off_index.cpu().tolist()
    adj = [[] for _ in range(num_bodies)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    color = [-1] * num_bodies
    for v in sorted(range(num_bodies), key=lambda i: -len(adj[i])):
        used = {color[n] for n in adj[v]}
        c = 0
        while c in used:
            c += 1
        color[v] = c
    ct = torch.tensor(color, device=device)
    return [torch.nonzero(ct == c).flatten() for c in range(int(ct.max()) + 1)]


@torch.no_grad()
def block_direction(problem: AbdProblem, q, g, *, sweeps: int = 1):
    diag, off_i, off_b = problem.hessian_blocks(q)
    b = diag.shape[0]
    gf = g.reshape(b, 12)
    d = torch.zeros_like(gf)
    colors = greedy_coloring(b, off_i)
    lu = torch.linalg.lu_factor(diag)
    for _ in range(sweeps):
        for idx in colors:
            coupling = torch.zeros_like(gf)
            if len(off_i):
                a, c = off_i[:, 0], off_i[:, 1]
                coupling.index_add_(0, a, torch.einsum("kij,kj->ki", off_b, d[c]))
                coupling.index_add_(0, c, torch.einsum("kji,kj->ki", off_b, d[a]))
            rhs = -(gf[idx] + coupling[idx])
            d[idx] = torch.linalg.lu_solve(lu[0][idx], lu[1][idx], rhs[:, :, None])[:, :, 0]
    return d.reshape(g.shape), len(colors)


@torch.no_grad()
def solve_step(problem: AbdProblem, q, *, max_iters=50, rel_tol=1e-6, abs_tol=0.0, sweeps=1,
               line_search=True) -> tuple:
    log = SolveLog()
    t0 = now()
    g = problem.gradient(q)
    log.record(problem.residual(g), t0)
    target = max(rel_tol * max(log.residual[0], problem.force_scale), abs_tol)
    for _ in range(max_iters):
        if log.residual[-1] <= target:
            log.status = "converged"
            break
        d, _ = block_direction(problem, q, g, sweeps=sweeps)
        q, g, alpha, s, ok = globalized_update(problem, q, g, d, line_search=line_search,
                                               groups=coupled_groups(q.shape[0], problem.coupling))
        log.record(problem.residual(g), t0, alpha, s)
        if not ok or float(alpha.max()) == 0.0:
            log.status = "stalled" if not ok else "truncated"
            break
    return q, log
