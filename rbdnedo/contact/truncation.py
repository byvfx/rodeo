"""Body-level, rigidity-preserving DAT (HANDOFF §3.3).

NeDO's DAT computes a per-vertex allowed fraction against division planes between contact pairs, then
clamps each vertex to a ball of radius `dat.radius` around the snapshot reference. Applying those
per-vertex fractions would shear a body, so we take α_b = min over the body's vertices of the
effective per-vertex fraction and apply q_b ← q_b + α_b Δq_b. Since every vertex then moves by
α_b ≤ its own allowed fraction along its own straight segment, DAT's guarantee carries over.

The ground half-space is handled the same way: a vertex may cover at most γ of its distance to the
ground plane (never below `ground_y`).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..abd.bodies import AffineBodies

UP = 1


@dataclass
class Truncation:
    q: torch.Tensor            # (B,4,3) truncated state
    alpha: torch.Tensor        # (B,) applied fraction per body
    needs_refresh: bool        # contact snapshot should be re-detected at the new positions


@torch.no_grad()
def truncate(bodies: AffineBodies, bridge, snapshot, q: torch.Tensor, dq: torch.Tensor, *,
             ground_gamma: float | None = None) -> Truncation:
    dat = bridge.dat
    x = bodies.positions(q).float().contiguous()
    dx = bodies.displacements(dq).float()
    proposed = (x + dx).contiguous()
    proj = dat.project(snapshot, proposed, x)
    moved = proj.positions - x                                   # = t_i · dx_i (same direction per vertex)
    num = (moved * dx).sum(1)
    den = (dx * dx).sum(1)
    frac = torch.where(den > 0, (num / den.clamp_min(1e-30)).clamp(0, 1), torch.ones_like(den))

    gy = bridge.params.ground_y
    if gy is not None:
        gamma = dat.gamma if ground_gamma is None else ground_gamma
        gap = (x[:, UP] - gy).clamp_min(0)
        down = (-dx[:, UP]).clamp_min(0)
        t = torch.where(down > gamma * gap, gamma * gap / down.clamp_min(1e-30), torch.ones_like(down))
        frac = torch.minimum(frac, t)

    alpha = torch.ones(bodies.num_bodies, device=q.device, dtype=frac.dtype)
    alpha.scatter_reduce_(0, bodies.vertex_body, frac, reduce="amin", include_self=True)
    alpha = alpha.to(q.dtype)
    alpha = torch.where(bodies.static, torch.zeros_like(alpha), alpha)
    q_new = q + alpha[:, None, None] * dq
    # Refresh when any vertex nears the edge of the snapshot's trust ball (same rule as NeDO).
    x_new = bodies.positions(q_new).float()
    far = (x_new - snapshot.reference).norm(dim=1).max() >= dat.radius * (1 - 1e-6)
    return Truncation(q_new, alpha, bool(far) or bool((alpha < 1).any()))
