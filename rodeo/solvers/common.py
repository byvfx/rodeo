"""Shared pieces of the reference solvers: iteration log, globalized (truncated + line-searched) update."""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import torch

from .problem import AbdProblem


def now() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


@dataclass
class SolveLog:
    """Per-iteration trace of one time step. Entry k is the state *before* iteration k (entry 0 = start)."""
    residual: list[float] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)
    alpha_min: list[float] = field(default_factory=list)     # min body truncation fraction of the last update
    alpha_mean: list[float] = field(default_factory=list)
    line_search: list[float] = field(default_factory=list)   # accepted global step scale
    status: str = "max_iters"
    retries: int = 0                                         # times the step was solved again from its start

    def record(self, residual, t0, alpha=None, s=1.0):
        self.residual.append(float(residual))
        self.seconds.append(now() - t0)
        self.alpha_min.append(float(alpha.min()) if alpha is not None else 1.0)
        self.alpha_mean.append(float(alpha.mean()) if alpha is not None else 1.0)
        self.line_search.append(float(s))

    @property
    def relative(self):
        r0 = max(self.residual[0], 1e-300)
        return [r / r0 for r in self.residual]


@torch.no_grad()
def coupled_groups(num_bodies: int, off_index: torch.Tensor) -> torch.Tensor:
    """(B,) label of each body's connected component in the graph of coupled body pairs (contact, constraints)."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(off_index) == 0:
        return torch.arange(num_bodies, device=off_index.device)
    i = off_index.cpu().numpy()
    adjacency = coo_matrix((np.ones(len(i)), (i[:, 0], i[:, 1])), shape=(num_bodies, num_bodies))
    return torch.as_tensor(connected_components(adjacency, directed=False)[1], device=off_index.device)


@torch.no_grad()
def inertial_start(problem: AbdProblem, q, *, passes: int = 8):
    """Truncated moves from the step-start state toward the inertial target q̃ = q + h v.

    One truncated move covers at most the contact trust ball (a few mm near other bodies), so a fast body
    needs several; each pass costs one truncation and one contact detection, against a Hessian, a linear
    solve and a line search for a Newton iteration over the same distance. Every pass moves along a straight
    truncated segment, so the result is as collision-free as any other iterate. The move is kept only if it
    does not raise the step's energy (it can with stiff constraints); otherwise the start state is returned.
    Returns (q, passes used); 0 passes = no move.
    """
    q0, used = q, 0
    for _ in range(passes):
        dq = (problem.q_tilde - q) * problem.free
        size = dq.flatten(1).norm(dim=1)
        if float(size.max()) == 0.0:
            break
        res = problem.truncate(q, dq)
        if res.needs_refresh:
            problem.refresh(res.q)
        q, used = res.q, used + 1
        if float((res.alpha * size).max()) <= 1e-9 * float(size.max()):   # every moving body is blocked
            break
    if used and not problem.value(q) <= problem.value(q0):
        problem.refresh(q0)
        return q0, 0
    return q, used


@torch.no_grad()
def globalized_update(problem: AbdProblem, q, g, d, *, armijo=1e-4, max_backtracks=12, line_search=True,
                      groups=None, strict=True):
    """q ← q + s · (α_b d_b): body-level DAT truncation, then backtracking on the merit.

    Accepts the largest s = 2^-j with Armijo decrease of `problem.value` or, where the energy is flat (or is not
    an energy), sufficient decrease of the residual norm; `strict=False` lets the residual decide everywhere, as
    before 2026-12-20. Returns (q_new, g_new, alpha, s, ok).

    Cutting coupled bodies back by different fractions can turn a descent direction into an ascent one
    (seen at hard impacts: g·d < 0 but g·(α∘d) > 0, and then no s is accepted). With `groups` (a label per
    body, see `coupled_groups`) the update falls back to one fraction per group, its smallest α: a Newton
    direction decouples between groups, so that step descends again, and a smaller fraction along the same
    segment keeps the truncation's guarantee. An update that is already uphill at its start takes the fallback
    first: backtracking along it only ran through every step size in vain (12 energy evaluations in a third of
    the iterations of the packed scaffold, EXPERIMENTS.md 2026-12-24).
    """
    res = problem.truncate(q, d)
    step = res.q - q
    if line_search and groups is not None:
        low = torch.ones(int(groups.max()) + 1, dtype=res.alpha.dtype, device=q.device)
        low.scatter_reduce_(0, groups, res.alpha, reduce="amin", include_self=True)
        alpha = low[groups]
        per_group = type(res)(q + alpha[:, None, None] * d, alpha, res.needs_refresh)
        uphill = strict and getattr(problem, "conservative", True) and float((g * step).sum()) > 0.0
        for way in ((per_group, res) if uphill else (res, per_group)):
            out = _backtrack(problem, q, g, way, way.q - q, armijo, max_backtracks, strict)
            if out is not None:
                return out
        return q, g, per_group.alpha, 0.0, False
    if not line_search:
        q_new = res.q
        problem.refresh(q_new) if res.needs_refresh else None
        return q_new, problem.gradient(q_new), res.alpha, 1.0, True
    out = _backtrack(problem, q, g, res, step, armijo, max_backtracks, strict)
    return out if out is not None else (q, g, res.alpha, 0.0, False)


FLAT = 1.0e-9      # energy changes below this fraction of the energy do not tell a good step from a bad one


def _backtrack(problem, q, g, res, step, armijo, max_backtracks, strict=True):
    if not bool(step.any()):
        return None                     # nothing may move: no progress, whatever the merit says
    strict = strict and getattr(problem, "conservative", True)
    slope = float((g * step).sum())
    e0 = problem.value(q)
    r0 = problem.residual(g)
    s = 1.0
    for _ in range(max_backtracks):
        qt = q + s * step
        e = problem.value(qt)
        accept = e <= e0 + armijo * s * min(slope, 0.0)
        gt = None
        if not accept and (not strict or e <= e0 + FLAT * max(abs(e0), 1.0)):
            # Second merit: sufficient decrease of the residual. Near convergence the energy change of a
            # step (~1e-8) is below the kinks of the contact energy, and NeDO's own friction is not a
            # gradient, so the energy test alone rejects good Newton steps. Only there: a step that raises
            # the energy can lower the residual too, and taking such steps let Newton wander for hundreds
            # of iterations (sliding contacts, EXPERIMENTS.md 2026-12-20).
            gt = problem.gradient(qt)
            accept = problem.residual(gt) <= (1.0 - 0.1 * s) * r0
        if accept:
            if res.needs_refresh:
                problem.refresh(qt)
                gt = None
            return qt, (problem.gradient(qt) if gt is None else gt), res.alpha, s, True
        s *= 0.5
    return None


def set_deterministic(on: bool = True) -> None:
    """Make repeated runs bit-identical on one machine (off by default: 40 to 55 % slower on the breaking wall,
    about 10 % on the Houdini wall; EXPERIMENTS.md 2026-12-18).

    Sums over repeated indices (`index_add_`: glue, joints, contact forces per body) are added in no fixed order
    on CUDA, so two runs differ in the last digit; a breaking scene amplifies that into a different collapse. The
    contact kernels add up the same way, so the contact sums run in PyTorch while this is on.
    Newton runs were also bit-identical between two different GPUs; the network's `nn.Linear` was not
    (cuBLAS rounds the biased product differently per GPU), so hybrid and network runs match only on one GPU.
    Call before the first CUDA operation: cuBLAS reads `CUBLAS_WORKSPACE_CONFIG` when it starts.
    """
    import os

    if on:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(on)
