"""Animated bodies: bodies that follow keyed poses, push whatever they meet, and can be released.

An animated body stays a simulated body, pulled to its key pose q* by a stiff copy of its inertia term,

    V = w / (2h²) ‖q − q*‖²_M          (w = `weight`, per body; M the body's 4×4 mass matrix)

so it is to the step what a hard constraint is to a pair of bodies: a penalty, not an exact condition. With
nothing in the way the step ends at (w q* + q̃ − h² g) / (1 + w), within h² g / w of the key (0.007 mm at
w = 1e4, h = 1/120 s). A load F moves it by F h² / (w m): the weight is how hard it pushes, and something
immovable in its path stops it instead of being passed through. Contact needs no special case: the body is
detected, truncated and kept free of intersections like any other.

Keys are the poses at the END of each step: step s (counted from 0) pulls to `poses[s]`; after the last key the
last pose is held. `release[n]` is the number of animated steps of body n: from step `release[n]` on it is a
free body, and its velocity is the one it had on its last animated step, (q − q_start) / h, which is the
animation's (HANDOFF Phase 3: "a released animated body keeps its animation's velocity"). State changes happen
between time steps only (`update`), like every other switch.

The body network does not know about animated bodies (no input for the pull); use the reference solvers.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..abd import energy_inertia as EI

NEVER = 2 ** 62


def rigid_path(q_body: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor, pivot=None) -> torch.Tensor:
    """Key poses (T,4,3) of one body from its pose `q_body` (4,3): at key t every point x of the body is at
    R_t (x − pivot) + pivot + t_t. `rotation` (T,3,3), `translation` (T,3); the pivot defaults to the centre."""
    p, rows = q_body[0], q_body[1:]                          # x = p + rowsᵀ r
    c = p if pivot is None else torch.as_tensor(pivot, dtype=q_body.dtype, device=q_body.device)
    centre = (rotation @ (p - c)) + c + translation          # (T,3)
    return torch.cat([centre[:, None, :], rows[None] @ rotation.transpose(1, 2)], 1)


@dataclass
class AnimationSet:
    body: torch.Tensor          # (N,) int64, each body at most once
    poses: torch.Tensor         # (T, N, 4, 3) key poses, one per step
    m4: torch.Tensor            # (N, 4, 4) mass matrices of those bodies
    weight: torch.Tensor        # (N,) w
    release: torch.Tensor       # (N,) int64: number of animated steps (NEVER: animated for good)
    active: torch.Tensor        # (N,) bool
    step: int = 0
    target: torch.Tensor | None = None

    @classmethod
    def build(cls, bodies, body, poses, *, weight=1.0e4, release=None):
        dev, dt = poses.device, poses.dtype
        body = torch.as_tensor(body, dtype=torch.int64, device=dev)
        n = len(body)
        if len(torch.unique(body)) != n:
            raise ValueError("a body is animated twice")
        if bool(bodies.static.to(dev)[body].any()):
            raise ValueError("a static body cannot be animated")
        if poses.shape[1:] != (n, 4, 3):
            raise ValueError(f"poses {tuple(poses.shape)}: expected (steps, {n}, 4, 3)")
        rel = torch.full((n,), NEVER, dtype=torch.int64, device=dev) if release is None else \
            torch.as_tensor(release, dtype=torch.int64, device=dev).expand(n).clone()
        return cls(body, poses, bodies.m4.to(dt).to(dev)[body], torch.as_tensor(weight, dtype=dt, device=dev).expand(n).clone(),
                   rel, rel > 0)

    def __len__(self):
        return len(self.body)

    def begin_step(self, q):
        self.target = self.poses[min(self.step, len(self.poses) - 1)]

    def _scaled(self):
        return self.m4 * (self.weight * self.active.to(self.weight.dtype))[:, None, None]

    def value(self, q, h):
        return EI.inertia_value(q[self.body], self.target, self._scaled(), h)

    def gradient(self, q, h):
        out = torch.zeros_like(q)
        out.index_add_(0, self.body, EI.inertia_gradient(q[self.body], self.target, self._scaled(), h))
        return out

    def hessian(self, q, h, *, psd=True):
        """(diag (B,12,12), no off-diagonal pairs), in the layout of `ConstraintSet.hessian`."""
        diag = torch.zeros(q.shape[0], 12, 12, dtype=q.dtype, device=q.device)
        diag.index_add_(0, self.body, EI.inertia_hessian(self._scaled(), h))
        return (diag, torch.zeros((0, 2), dtype=torch.int64, device=q.device),
                torch.zeros((0, 12, 12), dtype=q.dtype, device=q.device))

    @torch.no_grad()
    def update(self, q, h: float | None = None) -> int:
        """End of a step: count it and release the bodies whose animated steps are done. Returns the number released."""
        self.step += 1
        released = self.active & (self.step >= self.release)
        self.active = self.active & ~released
        return int(released.sum())

    def error(self, q) -> torch.Tensor:
        """(N,) distance of each animated body's centre from its current key (0 for released bodies)."""
        if self.target is None:
            return torch.zeros(len(self), dtype=q.dtype, device=q.device)
        return (q[self.body, 0] - self.target[:, 0]).norm(dim=1) * self.active.to(q.dtype)
