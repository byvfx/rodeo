"""Projected Newton over all bodies: the ground-truth reference solver (HANDOFF §7 Phase 1.3a).

Hessian: inertia (M/h²) + PSD-projected orthogonality blocks + Gauss–Newton contact/friction blocks
(PSD by construction), assembled as a dense (12B)² matrix and solved by Cholesky. Dense is deliberate:
it is the simplest thing that is certainly right, and fine up to ~500 bodies (6000²) on the GPU.
"""
from __future__ import annotations

import torch

from .common import SolveLog, coupled_groups, globalized_update, now
from .problem import AbdProblem


def assemble_dense(diag, off_index, off_blocks):
    b = diag.shape[0]
    h = torch.zeros((b, 12, b, 12), dtype=diag.dtype, device=diag.device)
    idx = torch.arange(b, device=diag.device)
    h[idx, :, idx, :] = diag
    if len(off_index):
        a, c = off_index[:, 0], off_index[:, 1]
        h[a, :, c, :] = off_blocks
        h[c, :, a, :] = off_blocks.transpose(1, 2)
    return h.reshape(12 * b, 12 * b)


@torch.no_grad()
def newton_direction(problem: AbdProblem, q, g, *, regularization=1e-9):
    diag, off_i, off_b = problem.hessian_blocks(q)
    h = assemble_dense(diag, off_i, off_b)
    n = h.shape[0]
    scale = h.diagonal().abs().mean()
    eye = torch.eye(n, dtype=h.dtype, device=h.device)
    reg = regularization
    for _ in range(8):
        chol, info = torch.linalg.cholesky_ex(h + reg * scale * eye)
        if int(info) == 0:
            break
        reg *= 100.0
    d = torch.cholesky_solve(-g.reshape(n, 1), chol).reshape(g.shape)
    return d


@torch.no_grad()
def solve_step(problem: AbdProblem, q, *, max_iters=50, rel_tol=1e-6, abs_tol=0.0, line_search=True) -> tuple:
    """Run Newton on the current step (after `problem.begin_step`). Returns (q, SolveLog)."""
    log = SolveLog()
    t0 = now()
    g = problem.gradient(q)
    log.record(problem.residual(g), t0)
    target = max(rel_tol * max(log.residual[0], problem.force_scale), abs_tol)
    for _ in range(max_iters):
        if log.residual[-1] <= target:
            log.status = "converged"
            break
        d = newton_direction(problem, q, g)
        q, g, alpha, s, ok = globalized_update(problem, q, g, d, line_search=line_search,
                                               groups=coupled_groups(q.shape[0], problem.coupling))
        log.record(problem.residual(g), t0, alpha, s)
        if not ok or float(alpha.max()) == 0.0:
            log.status = "stalled" if not ok else "truncated"
            break
    return q, log
