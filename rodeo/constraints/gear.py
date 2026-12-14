"""Gear between two affine bodies (Phase 3, Tier 2): their turns about one axis each stay in a fixed ratio.

Bullet's gear constraint is a condition on velocities, ω_a · n_a + ratio · ω_b · n_b = 0, with the axes n fixed
in the bodies. There is no position energy for it between affine bodies (no angle is stored), but there is
one for a time step. With A₀ the body's frame at the step start, S = A A₀⁻¹ is its rotation over the step and

    φ = 2 atan2(n · axial(S), 1 + tr S)        the turn of S about n = A₀ n_rest / ‖A₀ n_rest‖ (swing–twist split)

is the angle it turned about its axis: h ω · n to second order. The gear is the penalty

    V = ½ k (e + φ_a + ratio · φ_b)²

where e is the mismatch left by the earlier steps, e ← e + φ_a + ratio · φ_b at each step start (`hold`, the
default). With that the gear keeps the two angles in ratio, not only the two speeds: what one step leaves is taken
back in the next. Without it (e = 0) it is Bullet's velocity gear, where the steps' mismatches add up; with a
hard gear, k = factor · J / h² (`types.gear`), they are small either way (2.5e-5 rad after 2 s in the test).

Sign as in Bullet: ratio 1 on parallel axes turns the bodies in opposite directions (meshing wheels); a negative
ratio turns them the same way (a belt). A gear holds no position: each body needs its own hinge.

Derivatives as in `joint.py`: reverse-mode automatic differentiation of each gear's 24 coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.func import grad, jacrev, vmap

from .joint import pair_gradient, pair_hessian


def _turn(rows, inverse0, n):
    """Turn of A A₀⁻¹ about the unit axis n. rows (3,3) = Aᵀ (the body's q[1:])."""
    s = rows.T @ inverse0
    axial = torch.stack([s[2, 1] - s[1, 2], s[0, 2] - s[2, 0], s[1, 0] - s[0, 1]])
    return 2.0 * torch.atan2((n * axial).sum(), 1.0 + s[0, 0] + s[1, 1] + s[2, 2])


def _mismatch(x, inv_a, inv_b, na, nb, ratio):
    return _turn(x[:12].reshape(4, 3)[1:], inv_a, na) + ratio * _turn(x[12:].reshape(4, 3)[1:], inv_b, nb)


def _energy(x, inv_a, inv_b, na, nb, ratio, k, error):
    return 0.5 * k * (error + _mismatch(x, inv_a, inv_b, na, nb, ratio)) ** 2


@dataclass
class GearSet:
    body_a: torch.Tensor        # (K,) int64
    body_b: torch.Tensor        # (K,) int64 (a body, not the world)
    axis_a: torch.Tensor        # (K, 3) gear axis in body a's rest coordinates
    axis_b: torch.Tensor        # (K, 3)
    ratio: torch.Tensor         # (K,)
    stiffness: torch.Tensor     # (K,) [N·m/rad]
    hold: torch.Tensor          # (K,) bool: carry the mismatch of earlier steps (no drift)
    active: torch.Tensor        # (K,) bool
    error: torch.Tensor         # (K,) [rad] mismatch carried into the current step
    start: tuple | None = None  # (A_a₀⁻¹, A_b₀⁻¹, n_a, n_b) of the current step
    feedback: dict = field(default_factory=dict)
    strength: torch.Tensor | None = None    # (K,) breaking torque [N·m] (None: never)

    @classmethod
    def build(cls, q, body_a, body_b, axis_a, axis_b, *, ratio, stiffness, hold=True, strength=float("inf")):
        """Gears at the pose q. `axis_a`, `axis_b` ((3,) or (K,3)) are the world axes of the two bodies now."""
        dt, dev = q.dtype, q.device
        a = torch.as_tensor(body_a, dtype=torch.int64, device=dev)
        b = torch.as_tensor(body_b, dtype=torch.int64, device=dev)
        if bool((b < 0).any()) or bool((a == b).any()):
            raise ValueError("a gear joins two different bodies (not the world)")
        k = len(a)
        full = lambda x, *shape: torch.as_tensor(x, dtype=dt, device=dev).expand(k, *shape).clone()  # noqa: E731

        def local(body, axis):                                       # world n = A r  →  r = A⁻¹ n
            n = full(axis, 3)
            n = n / n.norm(dim=1, keepdim=True)
            return torch.linalg.solve(q[body, 1:].transpose(1, 2), n[:, :, None])[:, :, 0]

        return cls(a, b, local(a, axis_a), local(b, axis_b), full(ratio), full(stiffness),
                   torch.as_tensor(hold, dtype=torch.bool, device=dev).expand(k).clone(),
                   torch.ones(k, dtype=torch.bool, device=dev), torch.zeros(k, dtype=dt, device=dev), strength=full(strength))

    def __len__(self):
        return len(self.body_a)

    def _x(self, q):
        return torch.cat([q[self.body_a].reshape(-1, 12), q[self.body_b].reshape(-1, 12)], 1)

    def _frame(self, q):
        def one(body, axis):
            a = q[body, 1:].transpose(1, 2)
            n = (a @ axis[:, :, None])[:, :, 0]
            return torch.linalg.inv(a), n / n.norm(dim=1, keepdim=True)
        (ia, na), (ib, nb) = one(self.body_a, self.axis_a), one(self.body_b, self.axis_b)
        return ia, ib, na, nb

    def mismatch(self, q):
        """(K,) φ_a + ratio · φ_b of the current step at q (0 before the first step)."""
        if self.start is None:
            return torch.zeros(len(self), dtype=q.dtype, device=q.device)
        return vmap(_mismatch)(self._x(q), *self.start, self.ratio)

    def begin_step(self, q):
        if self.start is not None:                                   # close the step that ended at q
            self.error = torch.where(self.hold & self.active, self.error + self.mismatch(q), torch.zeros_like(self.error))
        self.start = self._frame(q)

    def _arguments(self, q):
        start = self.start if self.start is not None else self._frame(q)
        return self._x(q), *start, self.ratio, self.stiffness * self.active.to(q.dtype), self.error

    def value(self, q, h):
        return vmap(_energy)(*self._arguments(q)).sum()

    def gradient(self, q, h):
        return pair_gradient(q, self.body_a, self.body_b, vmap(grad(_energy))(*self._arguments(q)))

    def hessian(self, q, h, *, psd=True):
        """(diag (B,12,12), off_index (P,2) with a<b, off_blocks (P,12,12)), as `ConstraintSet.hessian`."""
        return pair_hessian(q, self.body_a, self.body_b, self.active, vmap(jacrev(grad(_energy)))(*self._arguments(q)),
                            psd)

    @torch.no_grad()
    def update(self, q, h: float | None = None) -> int:
        """Measure every gear at q (`feedback`): the mismatch [rad] and the torque k · mismatch; break the
        active ones whose torque passes their strength. Returns the number broken."""
        total = self.error + self.mismatch(q)
        self.feedback = {"error": total, "torque": self.active.to(q.dtype) * self.stiffness * total}
        if self.strength is None:
            return 0
        broken = self.active & (self.feedback["torque"].abs() > self.strength)
        self.active = self.active & ~broken
        return int(broken.sum())

    @torch.no_grad()
    def reset(self, q, index):
        """A gear that takes over starts with no mismatch."""
        self.error[index] = 0.0
