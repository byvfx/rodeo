"""Time stepping for affine bodies with any per-step solver (`solve_step(problem, q, **kw) -> (q, SolveLog)`)."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .common import SolveLog, now
from .problem import AbdProblem


@dataclass
class Rollout:
    q: torch.Tensor                      # (S+1, B, 4, 3) states at step boundaries
    seconds: list[float]                 # wall time per step
    logs: dict[int, SolveLog] = field(default_factory=dict)   # step index -> iteration trace
    final_residual: list[float] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)
    unconverged: list[int] = field(default_factory=list)      # steps the solver left above its tolerance
    status: str = "complete"


@torch.no_grad()
def simulate(problem: AbdProblem, q0: torch.Tensor, steps: int, solve_step, *, v0=None,
             keep_logs_every: int = 1, on_step=None, stop_if=None, **solver_kwargs) -> Rollout:
    q = q0.clone()
    v = torch.zeros_like(q) if v0 is None else v0.clone()
    out = Rollout(q=torch.empty((steps + 1, *q.shape), dtype=q.dtype, device=q.device), seconds=[])
    out.q[0] = q
    for step in range(steps):
        t0 = now()
        problem.begin_step(q, v)
        # Start the solve from the step's start state: it is collision-free by construction, and the
        # body-level truncation keeps every later iterate collision-free.
        q_new, log = solve_step(problem, q, **solver_kwargs)
        reason = "nan" if not torch.isfinite(q_new).all() else (stop_if(q_new) if stop_if is not None else None)
        if reason:
            out.status = f"{reason} at step {step}"
            out.q = out.q[: step + 1]
            break
        v = problem.end_step(q_new)
        q = q_new
        out.q[step + 1] = q
        out.seconds.append(now() - t0)
        out.final_residual.append(log.residual[-1])
        out.iterations.append(len(log.residual) - 1)
        if log.status != "converged":
            out.unconverged.append(step)
        if keep_logs_every and step % keep_logs_every == 0:
            out.logs[step] = log
        if on_step is not None:
            on_step(step, q, log)
    return out
