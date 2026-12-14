"""Joints with limits between affine bodies (Phase 3): cone twist and slider.

A joint has a frame on each body, made when the joint is built: columns (twist, up, out = twist × up) in the
body's rest coordinates, C_a on the constrained body a and C_b on the goal body b (or the world, body_b = −1).
In the world they are F_a = A_a C_a and F_b = A_b C_b, linear in q. With the anchors x_a, x_b as in
`anchor.py`:

    δ = F_bᵀ (x_a − x_b)          anchor offset in the goal frame (twist, up, out)
    M = F_bᵀ F_a                  relative rotation in the goal frame (a rotation while both bodies are rigid)

Limits are one-sided penalties on how far a coordinate is outside its range (zero inside, C¹ at the limit):

    position   v_i = δ_i − clamp(δ_i, lo_i, hi_i)                              lo = hi = 0 pins the axis
    swing      c = M[:, 0] is a's twist axis seen from b; θ = angle(c, twist), split into the tilt towards
               up and towards out: s = θ (c_up, c_out) / ‖(c_up, c_out)‖. The limit is the ellipse
               e = ‖(s_up / max_up, s_out / max_out)‖ ≤ 1, and the excess is σ = θ (1 − 1/e)⁺: the angle past
               the ellipse along the direction of the tilt. Both limits 0 lock the swing (σ = θ).
    twist      τ = 2 atan2(M_32 − M_23, 1 + tr M)   (the twist of the swing–twist split of M about the twist
               axis), excess t = τ − clamp(τ, −max_twist, max_twist)

    V = ½ k_lin ‖v‖² + c_lin/(2h) ‖v − v₀‖²  +  ½ k_ang (σ² + t²) + c_ang/(2h) [(σ − σ₀)² + (t − t₀)²]
      + ¼ k_m ‖M − T‖²_F + c_m/(4h) ‖M − M₀‖²_F          motor towards the relative rotation T

(₀: value at the step start; h the step size; V in the scaling of the step energy, as in `anchor.py`.)
k_ang and k_m are torsional stiffnesses [N·m/rad]: ‖M − T‖²_F ≈ 2φ² for a turn φ away from T. A motor with
`motor_follow` takes T = M₀ every step (Houdini's "Target Current Pose": it resists change, with no memory).

Cone twist = position pinned (or ranged), swing in an elliptical cone, twist in a range. Slider = sliding in a
range along the twist ("hinge") axis and turning about it up to a maximum, everything else locked. Both are
parameter presets (`cone_twist`, `slider`); stiffness comes from `types.joint` (hard or by frequency).

Derivatives: each joint's energy is a function of its two bodies' 24 coordinates, differentiated exactly by
reverse-mode automatic differentiation (`torch.func`), then scattered into the 12×12 body blocks. `psd` clamps
the negative eigenvalues of each joint's 24×24 block. With affine bodies M is only nearly a rotation; the
angles above are then smooth functions of q that agree with the rigid ones to first order in the stretch.

Not mapped from Bullet (velocity-level parameters without an energy counterpart): softness, bias factor,
relaxation factor, CFM, ERP, the motor's max impulse and correction time, and a motor target position.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch.func import grad, jacrev, vmap

TINY = 1e-24
INF = float("inf")


def cone_twist(max_twist, max_up, max_out, translation=((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))) -> dict:
    """Limits of a cone twist joint (radians; `translation` = (lo, hi) along twist, up, out; default pinned)."""
    return {"lin_lo": [float(r[0]) for r in translation], "lin_hi": [float(r[1]) for r in translation],
            "cone": [float(max_up), float(max_out)], "twist": float(max_twist)}


def slider(slide_range, max_rotation) -> dict:
    """Limits of a slider: `slide_range` = (lo, hi) along the hinge axis, `max_rotation` about it (radians)."""
    return {"lin_lo": [float(slide_range[0]), 0.0, 0.0], "lin_hi": [float(slide_range[1]), 0.0, 0.0],
            "cone": [0.0, 0.0], "twist": float(max_rotation)}


def _measure(x, ua, ub, ca, cb, lo, hi, cone, twist):
    """One joint: x (24,) = (q_a, q_b). → v (3,), σ, t, M (3,3), δ (3,), θ, τ."""
    qa, qb = x[:12].reshape(4, 3), x[12:].reshape(4, 3)
    fa, fb = qa[1:].T @ ca, qb[1:].T @ cb
    delta = fb.T @ (ua @ qa - ub @ qb)
    v = delta - torch.minimum(torch.maximum(delta, lo), hi)
    m = fb.T @ fa
    c = m[:, 0]
    rho = torch.sqrt(c[1] ** 2 + c[2] ** 2 + TINY)
    theta = torch.atan2(rho, c[0])
    s = c[1:] * (theta / rho)
    e = torch.sqrt(((s / cone.clamp_min(1e-9)) ** 2).sum() + TINY)
    sigma = torch.where((cone > 0).any(), theta * torch.relu(1.0 - 1.0 / e), theta)
    tau = 2.0 * torch.atan2(m[2, 1] - m[1, 2], 1.0 + m[0, 0] + m[1, 1] + m[2, 2])
    t = tau - torch.minimum(torch.maximum(tau, -twist), twist)
    return v, sigma, t, m, delta, theta, tau


def _energy(x, geometry, k, start, target):
    """One joint's V. k = (k_lin, c_lin/h, k_ang, c_ang/h, k_m, c_m/h); start = (v₀, σ₀, t₀, M₀)."""
    v, sigma, t, m, _, _, _ = _measure(x, *geometry)
    v0, s0, t0, m0 = start
    return (0.5 * k[0] * (v * v).sum() + 0.5 * k[1] * ((v - v0) ** 2).sum()
            + 0.5 * k[2] * (sigma ** 2 + t ** 2) + 0.5 * k[3] * ((sigma - s0) ** 2 + (t - t0) ** 2)
            + 0.25 * k[4] * ((m - target) ** 2).sum() + 0.25 * k[5] * ((m - m0) ** 2).sum())


@dataclass
class JointSet:
    body_a: torch.Tensor            # (K,) int64 constrained body
    body_b: torch.Tensor            # (K,) int64 goal body, −1 = world
    ua: torch.Tensor                # (K, 4) (1, anchor in body a's rest frame)
    ub: torch.Tensor                # (K, 4) same on body b; (1, world anchor) for the world
    ca: torch.Tensor                # (K, 3, 3) joint frame on a (columns twist, up, out; rest coordinates)
    cb: torch.Tensor                # (K, 3, 3) joint frame on b, or in the world
    lin_lo: torch.Tensor            # (K, 3) [m] range of δ along twist, up, out
    lin_hi: torch.Tensor
    cone: torch.Tensor              # (K, 2) [rad] max up, max out rotation (inf: free)
    twist: torch.Tensor             # (K,) [rad] max twist (inf: free)
    lin_stiffness: torch.Tensor     # (K,) [N/m]
    lin_damping: torch.Tensor       # (K,) [N·s/m]
    ang_stiffness: torch.Tensor     # (K,) [N·m/rad]
    ang_damping: torch.Tensor       # (K,) [N·m·s/rad]
    motor_stiffness: torch.Tensor   # (K,) [N·m/rad]
    motor_damping: torch.Tensor     # (K,) [N·m·s/rad]
    motor_target: torch.Tensor      # (K, 3, 3) T
    motor_follow: torch.Tensor      # (K,) bool: T = M at every step start
    active: torch.Tensor            # (K,) bool
    start: tuple | None = None
    feedback: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- construction

    @classmethod
    def build(cls, q, body_a, body_b, points, *, twist_axis, up_axis, lin_lo, lin_hi, cone, twist,
              lin_stiffness, ang_stiffness, lin_damping=0.0, ang_damping=0.0, motor_stiffness=0.0,
              motor_damping=0.0, motor_target=None, motor_follow=False, points_b=None,
              constrained_twist_axis=None, constrained_up_axis=None):
        """Joints at the pose q. `points` (K,3) are the world anchors on body a (`points_b` on b; default the
        same). `twist_axis`, `up_axis` ((3,) or (K,3), world, perpendicular) give the goal frame on b; the
        frame on a is the same unless the constrained axes are given. The motor target defaults to the
        relative rotation at q."""
        dt, dev = q.dtype, q.device
        t = lambda x: torch.as_tensor(x, dtype=dt, device=dev)  # noqa: E731
        a = torch.as_tensor(body_a, dtype=torch.int64, device=dev)
        b = torch.as_tensor(body_b, dtype=torch.int64, device=dev)
        k = len(a)
        bs = b.clamp_min(0)
        two = b >= 0
        full = lambda x, *shape: t(x).expand(k, *shape).clone()  # noqa: E731
        eye = torch.eye(3, dtype=dt, device=dev).expand(k, 3, 3)
        rows_a = q[a, 1:]
        rows_b = torch.where(two[:, None, None], q[bs, 1:], eye)
        origin_b = torch.where(two[:, None], q[bs, 0], torch.zeros(k, 3, dtype=dt, device=dev))

        def frame(tw, up):
            tw, up = full(tw, 3), full(up, 3)
            tw = tw / tw.norm(dim=1, keepdim=True)
            up = up - (up * tw).sum(1, keepdim=True) * tw
            up = up / up.norm(dim=1, keepdim=True)
            return torch.stack([tw, up, torch.linalg.cross(tw, up)], 2)

        def local(rows, origin, pts):                               # x = origin + rowsᵀ r
            r = torch.linalg.solve(rows.transpose(1, 2), (pts - origin)[:, :, None])[:, :, 0]
            return torch.cat([torch.ones(k, 1, dtype=dt, device=dev), r], 1)

        pa = t(points).reshape(k, 3)
        pb = pa if points_b is None else t(points_b).reshape(k, 3)
        wb = frame(twist_axis, up_axis)
        wa = wb if constrained_twist_axis is None else frame(constrained_twist_axis,
                                                             up_axis if constrained_up_axis is None else constrained_up_axis)
        ca = torch.linalg.solve(rows_a.transpose(1, 2), wa)         # F = A C, A = rowsᵀ
        cb = torch.linalg.solve(rows_b.transpose(1, 2), wb)
        target = wb.transpose(1, 2) @ wa if motor_target is None else full(motor_target, 3, 3)
        return cls(a, b, local(rows_a, q[a, 0], pa), local(rows_b, origin_b, pb), ca, cb, full(lin_lo, 3),
                   full(lin_hi, 3), full(cone, 2), full(twist), full(lin_stiffness), full(lin_damping),
                   full(ang_stiffness), full(ang_damping), full(motor_stiffness), full(motor_damping), target,
                   torch.as_tensor(motor_follow, dtype=torch.bool, device=dev).expand(k).clone(),
                   torch.ones(k, dtype=torch.bool, device=dev))

    def __len__(self):
        return len(self.body_a)

    # ---------------------------------------------------------------- per-joint coordinates

    def _x(self, q):
        """(K, 24): each joint's two bodies; the world is the identity frame at the origin."""
        two = self.body_b >= 0
        world = torch.zeros(4, 3, dtype=q.dtype, device=q.device)
        world[1:] = torch.eye(3, dtype=q.dtype, device=q.device)
        qb = torch.where(two[:, None, None], q[self.body_b.clamp_min(0)], world)
        return torch.cat([q[self.body_a].reshape(-1, 12), qb.reshape(-1, 12)], 1)

    def _geometry(self):
        return self.ua, self.ub, self.ca, self.cb, self.lin_lo, self.lin_hi, self.cone, self.twist

    def measure(self, q):
        """Per joint: v (K,3), σ, t, M (K,3,3), δ (K,3), swing angle θ, twist angle τ."""
        return vmap(_measure)(self._x(q), *self._geometry())

    def _arguments(self, q, h):
        on = self.active.to(q.dtype)
        k = len(self)
        if self.start is None:
            z = torch.zeros(k, dtype=q.dtype, device=q.device)
            start, damp = (z[:, None].expand(k, 3), z, z, z[:, None, None].expand(k, 3, 3)), 0.0
        else:
            start, damp = self.start, 1.0 / h
        coeff = torch.stack([self.lin_stiffness, self.lin_damping * damp, self.ang_stiffness, self.ang_damping * damp,
                             self.motor_stiffness, self.motor_damping * damp], 1) * on[:, None]
        return self._x(q), self._geometry(), coeff, start, self.motor_target

    def begin_step(self, q):
        v, sigma, t, m, _, _, _ = self.measure(q)
        self.start = (v.clone(), sigma.clone(), t.clone(), m.clone())
        self.motor_target = torch.where(self.motor_follow[:, None, None], m, self.motor_target)

    # ---------------------------------------------------------------- energy and derivatives

    def value(self, q, h):
        return vmap(_energy)(*self._arguments(q, h)).sum()

    def gradient(self, q, h):
        g = vmap(grad(_energy))(*self._arguments(q, h))
        two = self.body_b >= 0
        out = torch.zeros_like(q)
        out.index_add_(0, self.body_a, g[:, :12].reshape(-1, 4, 3))
        out.index_add_(0, self.body_b[two], g[two, 12:].reshape(-1, 4, 3))
        return out

    def hessian(self, q, h, *, psd=True):
        """(diag (B,12,12), off_index (P,2) with a<b, off_blocks (P,12,12)), as `ConstraintSet.hessian`."""
        hm = vmap(jacrev(grad(_energy)))(*self._arguments(q, h))     # reverse over reverse: 2.3× faster than forward
        hm = 0.5 * (hm + hm.transpose(1, 2))
        two = self.body_b >= 0
        keep = torch.ones(len(self), 24, dtype=q.dtype, device=q.device)
        keep[~two, 12:] = 0.0                                       # the world does not move
        hm = hm * keep[:, :, None] * keep[:, None, :]
        if psd and len(self):
            w, u = torch.linalg.eigh(hm)
            hm = (u * w.clamp_min(0.0)[:, None, :]) @ u.transpose(1, 2)
        diag = torch.zeros(q.shape[0], 12, 12, dtype=q.dtype, device=q.device)
        diag.index_add_(0, self.body_a, hm[:, :12, :12])
        diag.index_add_(0, self.body_b[two], hm[two, 12:, 12:])
        pair = self.active & two & (self.body_a != self.body_b)
        a, b, blk = self.body_a[pair], self.body_b[pair], hm[pair, :12, 12:]
        swap = a > b
        blk = torch.where(swap[:, None, None], blk.transpose(1, 2), blk)
        return diag, torch.stack([torch.minimum(a, b), torch.maximum(a, b)], 1), blk

    # ---------------------------------------------------------------- state (between steps)

    @torch.no_grad()
    def update(self, q, h: float | None = None) -> int:
        """Measure every joint at q (`feedback`). Joints do not break by themselves; returns 0."""
        v, sigma, t, _, delta, theta, tau = self.measure(q)
        on = self.active.to(q.dtype)
        self.feedback = {"force": on * self.lin_stiffness * v.norm(dim=1), "distance": v.norm(dim=1),
                         "torque": on * self.ang_stiffness * torch.sqrt(sigma ** 2 + t ** 2),
                         "angle": torch.sqrt(sigma ** 2 + t ** 2), "offset": delta, "swing": theta, "twist": tau}
        return 0


def degrees(x):
    return INF if x is None else math.radians(float(x))
