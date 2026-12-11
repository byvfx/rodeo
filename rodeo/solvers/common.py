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
def globalized_update(problem: AbdProblem, q, g, d, *, armijo=1e-4, max_backtracks=12, line_search=True):
    """q ← q + s · (α_b d_b): body-level DAT truncation, then backtracking on the merit.

    Accepts the largest s = 2^-j with Armijo decrease of `problem.value` or, failing that, sufficient
    decrease of the residual norm. Returns (q_new, g_new, alpha, s, ok).
    """
    res = problem.truncate(q, d)
    step = res.q - q
    if not line_search:
        q_new = res.q
        problem.refresh(q_new) if res.needs_refresh else None
        return q_new, problem.gradient(q_new), res.alpha, 1.0, True
    slope = float((g * step).sum())
    e0 = problem.value(q)
    r0 = problem.residual(g)
    s = 1.0
    for _ in range(max_backtracks):
        qt = q + s * step
        accept = problem.value(qt) <= e0 + armijo * s * min(slope, 0.0)
        gt = None
        if not accept:
            # Second merit: sufficient decrease of the residual. Near convergence the energy change of a
            # step (~1e-8) is below the kinks of the contact energy, and with friction the field is not
            # exactly a gradient, so the energy test alone rejects good Newton steps.
            gt = problem.gradient(qt)
            accept = problem.residual(gt) <= (1.0 - 0.1 * s) * r0
        if accept:
            if res.needs_refresh:
                problem.refresh(qt)
                gt = None
            return qt, (problem.gradient(qt) if gt is None else gt), res.alpha, s, True
        s *= 0.5
    return q, g, res.alpha, 0.0, False
