"""Animated bodies: bodies that follow keyed poses, push whatever they meet, and can be released.

An animated body stays a simulated body, pulled to its key pose q* by a stiff copy of its inertia term,

    V = w / (2h²) ‖q − q*‖²_M          (w = `weight`, per body; M the body's 4×4 mass matrix)

so it is to the step what a hard constraint is to a pair of bodies: a penalty, not an exact condition. With
nothing in the way the step ends at (w q* + q̃ − h² g) / (1 + w), within h² g / w of the key (0.007 mm at
w = 1e4, h = 1/120 s). A load F moves it by F h² / (w m): the weight is how hard it pushes, and something
immovable in its path stops it instead of being passed through. Contact needs no special case: the body is
detected, truncated and kept free of intersections like any other.

Maximum force. The pull saturates smoothly at the force `max_force` [N]: with s = ‖q − q*‖_M and
s₀ = max_force · h² / (w √m), V = (w/h²) s₀² (√(1 + s²/s₀²) − 1), which is ½ s² for s ≪ s₀ and s₀ s beyond. A
lag of max_force · h² / (w m) is where it bends: keep that well above the free tracking error h² g / w, and
prefer a small weight with a force limit (w = 10: 0.07 mm of error), since a sharp bend costs Newton iterations
(w = 1e4 with 1500 N on a 12.6 kg ball: 175 iterations a step against a glued wall). An unlimited pull (inf, the
default) meets a limit of the contact model: NeDO's contact force cannot exceed stiffness · radius per contact
point, glue breaks only between steps, so an unstoppable body driven into a glued wall closes the gap to zero
within one step and the truncation then holds everything in place (seen on the first run of the `ram` scene:
the ball stuck at the wall, 1 m behind its keys). With a maximum force below what its contacts can carry the
body is held up for the steps in which the bonds break, and then catches up.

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
    max_force: torch.Tensor     # (N,) [N] (inf: the pull is never capped)
    active: torch.Tensor        # (N,) bool
    step: int = 0
    target: torch.Tensor | None = None

    @classmethod
    def build(cls, bodies, body, poses, *, weight=1.0e4, release=None, max_force=float("inf")):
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
        full = lambda x: torch.as_tensor(x, dtype=dt, device=dev).expand(n).clone()  # noqa: E731
        return cls(body, poses, bodies.m4.to(dt).to(dev)[body], full(weight), rel, full(max_force), rel > 0)

    def __len__(self):
        return len(self.body)

    def begin_step(self, q):
        self.target = self.poses[min(self.step, len(self.poses) - 1)]

    def _terms(self, q, h):
        """M d for d = q − q* (N,4,3), r = √(1 + s²/s₀²) (N,; 1 without a force limit), 1/s₀² (N,), k = w / h²
        (0 for released bodies)."""
        d = q[self.body] - self.target
        md = self.m4 @ d
        s2 = (d * md).sum((1, 2)).clamp_min(0.0)
        k = self.weight * self.active.to(self.weight.dtype) / (h * h)
        inv = (self.weight * self.m4[:, 0, 0].sqrt() / (self.max_force * h * h)) ** 2      # 1/s₀²; 0 for max_force = inf
        return md, s2, torch.sqrt(1.0 + s2 * inv), inv, k

    def value(self, q, h):
        _, s2, r, _, k = self._terms(q, h)
        return (k * s2 / (1.0 + r)).sum()               # = k s₀² (r − 1), also right for s₀ = inf

    def gradient(self, q, h):
        md, _, r, _, k = self._terms(q, h)
        out = torch.zeros_like(q)
        out.index_add_(0, self.body, (k / r)[:, None, None] * md)
        return out

    def hessian(self, q, h, *, psd=True):
        """(diag (B,12,12), no off-diagonal pairs), in the layout of `ConstraintSet.hessian`. The block is
        k (M/r − (M d)(M d)ᵀ / (s₀² r³)): positive definite as it is."""
        md, _, r, inv, k = self._terms(q, h)
        m12 = EI.inertia_hessian(self.m4, 1.0)
        v = md.reshape(-1, 12)
        blocks = (k / r)[:, None, None] * (m12 - (inv / (r * r))[:, None, None] * v[:, :, None] * v[:, None, :])
        diag = torch.zeros(q.shape[0], 12, 12, dtype=q.dtype, device=q.device)
        diag.index_add_(0, self.body, blocks)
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
