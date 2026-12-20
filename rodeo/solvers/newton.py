"""Projected Newton over all bodies: the ground-truth reference solver (HANDOFF §7 Phase 1.3a).

Hessian: inertia (M/h²) + PSD-projected orthogonality blocks + Gauss–Newton contact/friction blocks
(PSD by construction; friction with its secant stiffness), assembled as a dense (12B)² matrix and
solved by Cholesky. Dense is deliberate: it is the simplest thing that is certainly right, and fine up to ~500 bodies (6000²) on the GPU.
"""
from __future__ import annotations

import torch

from .common import SolveLog, coupled_groups, globalized_update, inertial_start, now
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
def newton_direction(problem: AbdProblem, q, g, *, regularization=1e-9, secant_friction=True):
    diag, off_i, off_b = problem.hessian_blocks(q, secant_friction=secant_friction)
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
def solve_step(problem: AbdProblem, q, *, max_iters=50, rel_tol=1e-6, abs_tol=0.0, line_search=True,
               start_passes=0, secant_friction="auto", strict=True) -> tuple:
    """Run Newton on the current step (after `problem.begin_step`). Returns (q, SolveLog).

    `start_passes` > 0: first move toward the inertial target (`common.inertial_start`, at most that many
    truncated moves). The tolerance is still relative to the residual of the step-start state, and the move
    is entry 1 of the log, so iteration counts with and without it compare like for like.

    `secant_friction`: the friction part of the Hessian, see `ContactBridge.hessian_terms`. False is the exact one: it
    overshoots on sliding contacts far from the solution, but converges quadratically near it. True is the secant one:
    safe far away, but near the solution a sliding contact then converges only linearly (0.87 per iteration on a box
    hit by a box). "auto" starts with the secant one and changes to the other after every iteration that did not
    halve the residual (EXPERIMENTS.md 2026-12-20).
    `strict`: see `common.globalized_update`. Both False is the solver before 2026-12-20."""
    log = SolveLog()
    t0 = now()
    g = problem.gradient(q)
    log.record(problem.residual(g), t0)
    target = max(rel_tol * max(log.residual[0], problem.force_scale), abs_tol)
    if start_passes:
        q, used = inertial_start(problem, q, passes=start_passes)
        if used:
            g = problem.gradient(q)
            log.record(problem.residual(g), t0)
    secant = bool(secant_friction)
    for _ in range(max_iters):
        if log.residual[-1] <= target:
            log.status = "converged"
            break
        d = newton_direction(problem, q, g, secant_friction=secant)
        before = q
        q, g, alpha, s, ok = globalized_update(problem, q, g, d, line_search=line_search,
                                               groups=coupled_groups(q.shape[0], problem.coupling), strict=strict)
        log.record(problem.residual(g), t0, alpha, s)
        if not ok or float(alpha.max()) == 0.0 or float((q - before).abs().max()) < 1e-14:
            log.status = "stalled" if not ok else "truncated"
            break
        if secant_friction == "auto" and log.residual[-1] > 0.5 * log.residual[-2]:
            secant = not secant
    if log.residual[-1] <= target:
        log.status = "converged"        # on the last iteration allowed, or just before nothing moved any more
    return q, log
