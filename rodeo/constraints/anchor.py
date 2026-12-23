"""Anchor constraints between affine bodies (HANDOFF §3.5 and Phase 3): glue, spring, hard and soft.

A constraint joins anchor point x_a = p_a + A_a r_a on body a to x_b on body b, or to a fixed world point
(body_b = −1). With d = x_a − x_b, r = ‖d‖, n = d / r and step size h, its potential, in the scaling of the
step energy (incremental potential divided by h²), is

    V = ½ k (r − L)²                                  position: glue is L = 0, a spring has rest length L
      + c/(2h) (r − r₀)²        if L > 0              damping along the line (r₀ = r at the step start)
      + c/(2h) ‖d − d₀‖²        if L = 0              damping of the relative anchor velocity
      + ½ k_rot ‖A_a − A_b R‖²_F                      rotation: R = A_b⁻¹ A_a when the constraint was made
      + c_rot/(2h) ‖E − E₀‖²_F                        rotation damping: E = A_a − A_b R, E₀ at the step start

d and A are linear in q, so only the rest length makes V non-quadratic:

    ∂/∂d ½k(r − L)²   = k (1 − L/r) d
    ∂²/∂d² ½k(r − L)² = k [ (1 − L/r) I + (L/r) n nᵀ ]      (indefinite for r < L; `psd` clamps 1 − L/r at 0)

The damping terms are Rayleigh dissipation −c·(rate) under implicit Euler. Constraints change state only
between time steps (`update`): one breaks when its force k|r − L| or torque 2 k_rot sin θ passes its strength,
or its accumulated impact passes its impact strength. `feedback` holds force, distance, torque, angle and impact
per constraint, as on a Houdini constraint network.

Impact (Houdini glue: strength as an impulse, half-life, propagation; the docs give no formula, this rule is
ours): `update` is given the contact impulse on every body over the step, J_b = h Σ ‖contact force on a vertex
of b‖ [N·s]. Each body shares its impulse equally among its active constraints; a constraint adds what its two
bodies give it to its `impact`, which decays between steps by 0.5^(h / half_life) (half-life inf: it never
fades; 0: only this step counts). Propagation then runs `propagation_iterations` times: each constraint moves
by `propagation_rate` towards the mean impact of the active constraints on its two bodies, so a blow spreads
to the neighbouring bonds. A body at rest on something feeds its bonds m g h a step: with half-life T that
settles near m g T / ln 2, which the impact strength has to exceed.

`impact_rule = "houdini"` follows the description and worked example in Houdini's glue help instead (dop/glueconrel,
Propagation Rate): the impulses spread over the bodies first and are not shared out. Each of `propagation_iterations`
rounds, every body sends its impulse to itself with weight 1 and across each active constraint with that constraint's
`propagation_rate` (clamped to [0, 1]), in proportion to the weights; then each constraint adds the impulses of both
its bodies. Houdini's example: A gets 1000, rates 1 to B and 0.5 to C; one round gives A 400, B 400, C 200, so A–B
gains 800 and A–C 600. A constraint to the world takes body a's impulse only. Houdini also gives each bond its own
number of rounds; here the set has one.

For a relative rotation by an angle θ, ‖E‖²_F = 4(1 − cos θ) ≈ 2θ², so the rotation energy is 2 k_rot (1 − cos θ),
its restoring torque 2 k_rot sin θ, the torsional stiffness 2 k_rot and the torsional damping 2 c_rot. θ is the
angle between R and the rotation part (polar factor) of the current A_b⁻¹ A_a, so a stretch alone has no torque
and no angle. Hard and soft constraints are parameter choices of this energy (`rodeo.constraints.types`).

Plasticity (soft constraints; also between time steps, in `update`): where the position error s = |r − L|
passes `plastic_threshold`, the rest state moves towards the current one by Δ = min(1, rate·h)(s − threshold):
the rest length for L > 0, the anchor on body b (or the world anchor) for L = 0. Where the angle passes
`rot_plastic_threshold`, R moves towards the current relative rotation by the same rule. On a step with flow
the stiffness is multiplied by hardening^min(1, rate·h) and the damping by its square root (the damping
ratio is kept). Houdini documents these parameters without a formula; this rule is ours.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

EPS = 1e-12


def _skew(w):
    z = torch.zeros_like(w[:, 0])
    return torch.stack([torch.stack([z, -w[:, 2], w[:, 1]], 1), torch.stack([w[:, 2], z, -w[:, 0]], 1),
                        torch.stack([-w[:, 1], w[:, 0], z], 1)], 1)


def _rotation(m):
    """Nearest rotation (K,3,3) to each matrix (polar factor)."""
    u, _, vt = torch.linalg.svd(m)
    flip = torch.ones(len(m), 3, dtype=m.dtype, device=m.device)
    flip[:, 2] = torch.linalg.det(u @ vt)
    return (u * flip[:, None, :]) @ vt


def _fraction_of(rot, t):
    """exp(t · log(rot)) for rotations (K,3,3) and fractions t (K,) (angles below π)."""
    cos = ((rot.diagonal(dim1=1, dim2=2).sum(1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    angle = torch.acos(cos)
    w = torch.stack([rot[:, 2, 1] - rot[:, 1, 2], rot[:, 0, 2] - rot[:, 2, 0], rot[:, 1, 0] - rot[:, 0, 1]], 1)
    axis = w / w.norm(dim=1, keepdim=True).clamp_min(EPS)
    return torch.linalg.matrix_exp(_skew(axis * (t * angle)[:, None]))


def _line(d, k, rest, psd):
    """Gradient (K,3) and Hessian (K,3,3) with respect to d of ½ k (‖d‖ − rest)²."""
    r = d.norm(dim=1).clamp_min(EPS)
    n = d / r[:, None]
    ratio = rest / r
    c1 = 1.0 - ratio
    eye = torch.eye(3, dtype=d.dtype, device=d.device)
    h = (c1.clamp_min(0.0) if psd else c1)[:, None, None] * eye + ratio[:, None, None] * n[:, :, None] * n[:, None, :]
    return (k * c1)[:, None] * d, k[:, None, None] * h


@dataclass
class ConstraintSet:
    body_a: torch.Tensor        # (K,) int64
    body_b: torch.Tensor        # (K,) int64, −1 = world
    ua: torch.Tensor            # (K, 4) (1, anchor in body a's rest frame)
    ub: torch.Tensor            # (K, 4) same for body b (unused for world anchors)
    world: torch.Tensor         # (K, 3) world anchor (used where body_b = −1)
    stiffness: torch.Tensor     # (K,) k [N/m]
    rest_length: torch.Tensor   # (K,) L [m]
    damping: torch.Tensor       # (K,) c [N·s/m]
    rot_stiffness: torch.Tensor  # (K,) k_rot [N·m]
    rot_rest: torch.Tensor      # (K, 3, 3) R
    strength: torch.Tensor      # (K,) breaking force [N] (inf: never)
    rot_strength: torch.Tensor  # (K,) breaking torque [N·m] (inf: never)
    active: torch.Tensor        # (K,) bool
    rot_damping: torch.Tensor | None = None             # (K,) c_rot [N·m·s]
    plastic_threshold: torch.Tensor | None = None       # (K,) [m] (inf: no plasticity)
    plastic_rate: torch.Tensor | None = None            # (K,) [1/s]
    plastic_hardening: torch.Tensor | None = None       # (K,) stiffness factor for a full step of flow
    rot_plastic_threshold: torch.Tensor | None = None   # (K,) [rad]
    rot_plastic_rate: torch.Tensor | None = None
    rot_plastic_hardening: torch.Tensor | None = None
    impact_strength: torch.Tensor | None = None         # (K,) breaking impact [N·s] (inf: never)
    half_life: torch.Tensor | None = None               # (K,) [s] of the accumulated impact (inf: no decay)
    propagation_rate: torch.Tensor | None = None        # (K,) share moved towards the neighbours per iteration
    impact: torch.Tensor | None = None                  # (K,) accumulated impact [N·s]
    propagation_iterations: int = 0
    track_impact: bool = False                          # measure impact (one more contact gradient a step) with no impact strength set
    impact_rule: str = "split"                          # "split": ours; "houdini": Houdini's glue (see the module text)
    d_start: torch.Tensor | None = None
    e_start: torch.Tensor | None = None
    feedback: dict = field(default_factory=dict)

    def __post_init__(self):
        for name, value in (("rot_damping", 0.0), ("plastic_threshold", float("inf")), ("plastic_rate", 0.0),
                            ("plastic_hardening", 1.0), ("rot_plastic_threshold", float("inf")),
                            ("rot_plastic_rate", 0.0), ("rot_plastic_hardening", 1.0), ("impact_strength", float("inf")),
                            ("half_life", float("inf")), ("propagation_rate", 0.0), ("impact", 0.0)):
            if getattr(self, name) is None:
                setattr(self, name, torch.full_like(self.stiffness, value))

    # ---------------------------------------------------------------- construction

    @classmethod
    def build(cls, q, body_a, body_b, points_a, points_b=None, *, stiffness, rest_length=None, damping=0.0,
              rot_stiffness=0.0, strength=float("inf"), rot_strength=float("inf"), rot_damping=0.0,
              plastic_threshold=float("inf"), plastic_rate=0.0, plastic_hardening=1.0,
              rot_plastic_threshold=float("inf"), rot_plastic_rate=0.0, rot_plastic_hardening=1.0,
              impact_strength=float("inf"), half_life=float("inf"), propagation_rate=0.0, propagation_iterations=0):
        """Constraints at the pose q. points_a (K,3) are world points attached to body a; points_b the
        points attached to body b (default: the same points, i.e. glue). rest_length defaults to the
        current distance. body_b = −1 attaches to the world at points_b."""
        dt, dev = q.dtype, q.device
        t = lambda x: torch.as_tensor(x, dtype=dt, device=dev)  # noqa: E731
        a = torch.as_tensor(body_a, dtype=torch.int64, device=dev)
        b = torch.as_tensor(body_b, dtype=torch.int64, device=dev)
        k = len(a)
        pa = t(points_a).reshape(k, 3)
        pb = pa if points_b is None else t(points_b).reshape(k, 3)
        bs = b.clamp_min(0)
        full = lambda x: t(x).expand(k).clone()  # noqa: E731

        def local(body, pts):
            p, rows = q[body, 0], q[body, 1:]                     # x = p + rowsᵀ r
            r = torch.linalg.solve(rows.transpose(1, 2), (pts - p)[:, :, None])[:, :, 0]
            return torch.cat([torch.ones(k, 1, dtype=dt, device=dev), r], 1)

        rows_a = q[a, 1:]
        rows_b = torch.where((b >= 0)[:, None, None], q[bs, 1:], torch.eye(3, dtype=dt, device=dev).expand(k, 3, 3))
        rot_rest = torch.linalg.solve(rows_b.transpose(1, 2), rows_a.transpose(1, 2))   # A_b⁻¹ A_a
        rest = (pa - pb).norm(dim=1) if rest_length is None else full(rest_length)
        return cls(a, b, local(a, pa), local(bs, pb), pb.clone(), full(stiffness), rest, full(damping),
                   full(rot_stiffness), rot_rest, full(strength), full(rot_strength),
                   torch.ones(k, dtype=torch.bool, device=dev), full(rot_damping), full(plastic_threshold),
                   full(plastic_rate), full(plastic_hardening), full(rot_plastic_threshold),
                   full(rot_plastic_rate), full(rot_plastic_hardening), full(impact_strength), full(half_life),
                   full(propagation_rate), propagation_iterations=int(propagation_iterations))

    def __len__(self):
        return len(self.body_a)

    # ---------------------------------------------------------------- kinematics

    def _state(self, q):
        """d (K,3), rotation residual e (K,3,3: row j = a^a_j − Σ_i R_ij a^b_i), masks."""
        two = self.body_b >= 0
        bs = self.body_b.clamp_min(0)
        xa = torch.einsum("nk,nkc->nc", self.ua, q[self.body_a])
        xb = torch.where(two[:, None], torch.einsum("nk,nkc->nc", self.ub, q[bs]), self.world)
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        rows_b = torch.where(two[:, None, None], q[bs, 1:], eye.expand(len(self), 3, 3))
        e = q[self.body_a, 1:] - self.rot_rest.transpose(1, 2) @ rows_b
        return xa - xb, e, two, bs

    def _on(self, x):
        return x * self.active.to(x.dtype)

    def begin_step(self, q):
        d, e, _, _ = self._state(q)
        self.d_start, self.e_start = d.clone(), e.clone()

    def _rot(self, e, h):
        """Rotation part: ∂V/∂E (K,3,3) and the factor of the identity in its Hessian (K,)."""
        kr, cr = self._on(self.rot_stiffness), self._on(self.rot_damping) / h
        g = kr[:, None, None] * e
        if self.e_start is None:
            return g, kr
        return g + cr[:, None, None] * (e - self.e_start), kr + cr

    def _terms(self, q, h, psd):
        """f = ∂V/∂d (K,3), H_d (K,3,3), e, masks."""
        d, e, two, bs = self._state(q)
        f, hd = _line(d, self._on(self.stiffness), self.rest_length, psd)
        c = self._on(self.damping) / h
        if self.d_start is not None and bool((c > 0).any()):
            axial = self.rest_length > 0
            fa, ha = _line(d, c * axial, self.d_start.norm(dim=1), psd)
            cv = c * ~axial
            eye = torch.eye(3, dtype=q.dtype, device=q.device)
            f = f + fa + cv[:, None] * (d - self.d_start)
            hd = hd + ha + cv[:, None, None] * eye
        return f, hd, e, two, bs

    # ---------------------------------------------------------------- energy and derivatives

    def value(self, q, h):
        d, e, _, _ = self._state(q)
        r = d.norm(dim=1)
        v = 0.5 * self._on(self.stiffness) * (r - self.rest_length) ** 2
        c = self._on(self.damping) / h
        if self.d_start is not None:
            axial = self.rest_length > 0
            v = v + 0.5 * c * torch.where(axial, (r - self.d_start.norm(dim=1)) ** 2,
                                          ((d - self.d_start) ** 2).sum(1))
        v = v + 0.5 * self._on(self.rot_stiffness) * (e * e).sum((1, 2))
        if self.e_start is not None:
            v = v + 0.5 * self._on(self.rot_damping) / h * ((e - self.e_start) ** 2).sum((1, 2))
        return v.sum()

    def gradient(self, q, h):
        f, _, e, two, bs = self._terms(q, h, False)
        ge, _ = self._rot(e, h)
        ga = self.ua[:, :, None] * f[:, None, :]
        ga[:, 1:] += ge
        gb = -self.ub[:, :, None] * f[:, None, :]
        gb[:, 1:] -= self.rot_rest @ ge
        out = torch.zeros_like(q)
        out.index_add_(0, self.body_a, ga)
        out.index_add_(0, bs[two], gb[two])
        return out

    def hessian(self, q, h, *, psd=True):
        """(diag (B,12,12), off_index (P,2) with a<b, off_blocks (P,12,12)); pairs may repeat."""
        _, hd, e, two, bs = self._terms(q, h, psd)
        k, nb = len(self), q.shape[0]
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        kr = self._rot(e, h)[1]

        def blocks(u, w, sign, rot):
            blk = sign * torch.einsum("nk,nl,ncd->nkcld", u, w, hd)
            blk[:, 1:, :, 1:, :] += torch.einsum("n,nkl,cd->nkcld", kr, rot, eye)
            return blk.reshape(k, 12, 12)

        r = self.rot_rest
        haa = blocks(self.ua, self.ua, 1.0, eye.expand(k, 3, 3))
        hbb = blocks(self.ub, self.ub, 1.0, r @ r.transpose(1, 2))
        hab = blocks(self.ua, self.ub, -1.0, -r.transpose(1, 2))    # [(j, c), (i, d)] = −k_rot R_ij δ_cd
        diag = torch.zeros(nb, 12, 12, dtype=q.dtype, device=q.device)
        diag.index_add_(0, self.body_a, haa)
        diag.index_add_(0, bs[two], hbb[two])
        # broken bonds have zero blocks: leave them out, or the solvers still see their bodies as coupled
        pair = self.active & two & (self.body_a != self.body_b)
        a, b, blk = self.body_a[pair], self.body_b[pair], hab[pair]
        swap = a > b
        blk = torch.where(swap[:, None, None], blk.transpose(1, 2), blk)
        return diag, torch.stack([torch.minimum(a, b), torch.maximum(a, b)], 1), blk

    # ---------------------------------------------------------------- state changes (between steps)

    @torch.no_grad()
    def update(self, q, h: float | None = None, body_impulse=None) -> int:
        """Measure every constraint at q, break the active ones over their strength, then let the plastic
        ones flow (needs the step size h). `body_impulse` (B,): the contact impulse on each body over the
        step, for the impact rule (see the module text). Returns the number broken."""
        d, _, two, bs = self._state(q)
        r = d.norm(dim=1)
        force = self._on(self.stiffness) * (r - self.rest_length).abs()
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        rows_b = torch.where(two[:, None, None], q[bs, 1:], eye.expand(len(self), 3, 3))
        rest, step, angle = self._relative_rotation(q, rows_b)
        torque = 2.0 * self._on(self.rot_stiffness) * torch.sin(angle)     # −∂/∂θ of 2 k_rot (1 − cos θ)
        self._strike(h, body_impulse)
        self.feedback = {"force": force, "distance": r, "torque": torque, "angle": angle, "impact": self.impact.clone()}
        broken = self.active & ((force > self.strength) | (torque > self.rot_strength) | (self.impact > self.impact_strength))
        self.active = self.active & ~broken
        if h is not None:
            self._flow(h, d, r, rows_b, rest, step, angle)
        return int(broken.sum())

    @torch.no_grad()
    def reset(self, q, index):
        """Give the constraints `index` their rest shape from the pose q (for one that takes over from a broken
        constraint). The rest rotation becomes the current relative rotation. A zero-length constraint (glue,
        hard, soft) gets body b's anchor moved to body a's; one with a rest length keeps its anchors and takes
        the current distance as its rest length."""
        a, b = self.body_a[index], self.body_b[index]
        two, bs = b >= 0, b.clamp_min(0)
        n = len(a)
        eye = torch.eye(3, dtype=q.dtype, device=q.device).expand(n, 3, 3)
        rows_b = torch.where(two[:, None, None], q[bs, 1:], eye)
        d = self._state(q)[0][index]
        xa = torch.einsum("nk,nkc->nc", self.ua[index], q[a])
        glue = self.rest_length[index] == 0
        r = torch.linalg.solve(rows_b.transpose(1, 2), (xa - q[bs, 0])[:, :, None])[:, :, 0]
        ub = torch.cat([torch.ones(n, 1, dtype=q.dtype, device=q.device), r], 1)
        self.ub[index] = torch.where((glue & two)[:, None], ub, self.ub[index])
        self.world[index] = torch.where((glue & ~two)[:, None], xa, self.world[index])
        self.rest_length[index] = torch.where(glue, self.rest_length[index], d.norm(dim=1))
        self.rot_rest[index] = torch.linalg.solve(rows_b.transpose(1, 2), q[a, 1:].transpose(1, 2))
        self.impact[index] = 0.0

    @property
    def wants_impact(self) -> bool:
        return self.track_impact or bool(torch.isfinite(self.impact_strength).any())

    def _strike(self, h, body_impulse):
        """Decay, add this step's impulses, propagate (see the module text)."""
        on = self.active.to(self.impact.dtype)
        two, bs = self.body_b >= 0, self.body_b.clamp_min(0)
        both = on * two.to(on.dtype)
        if h is not None:
            self.impact = self.impact * torch.where(self.half_life > 0, 0.5 ** (h / self.half_life.clamp_min(EPS)),
                                                    torch.zeros_like(self.impact))
        if body_impulse is None:
            self.impact = self.impact * on
            return
        nb = len(body_impulse)

        def per_body(x):
            out = torch.zeros(nb, dtype=x.dtype, device=x.device)
            out.index_add_(0, self.body_a, x * on)
            out.index_add_(0, bs, x * both)
            return out

        if self.impact_rule == "houdini":
            impulse = body_impulse.to(self.impact.dtype)
            weight = self.propagation_rate.clamp(0.0, 1.0) * both
            total = 1.0 + per_body(weight)
            for _ in range(self.propagation_iterations):
                sent = impulse / total
                moved = sent.clone()
                moved.index_add_(0, bs, weight * sent[self.body_a])
                moved.index_add_(0, self.body_a, weight * sent[bs])
                impulse = moved
            self.impact = (self.impact + impulse[self.body_a] + impulse[bs] * two.to(on.dtype)) * on
            return
        if self.impact_rule != "split":
            raise ValueError(f"impact_rule {self.impact_rule!r}: expected 'split' or 'houdini'")
        count = per_body(torch.ones_like(self.impact)).clamp_min(1.0)
        share = body_impulse.to(self.impact.dtype) / count
        self.impact = (self.impact + share[self.body_a] + share[bs] * two.to(on.dtype)) * on
        for _ in range(self.propagation_iterations):
            mean = per_body(self.impact) / count
            near = torch.where(two, 0.5 * (mean[self.body_a] + mean[bs]), mean[self.body_a])
            self.impact = (self.impact + self.propagation_rate * (near - self.impact)) * on

    def _relative_rotation(self, q, rows_b):
        """Polar factor of R (K,3,3), the turn from it to the current relative rotation (K,3,3), and its angle (K,)."""
        current = _rotation(torch.linalg.solve(rows_b.transpose(1, 2), q[self.body_a, 1:].transpose(1, 2)))
        rest = _rotation(self.rot_rest)
        step = rest.transpose(1, 2) @ current
        angle = torch.acos(((step.diagonal(dim1=1, dim2=2).sum(1) - 1.0) / 2.0).clamp(-1.0, 1.0))
        return rest, step, angle

    def _flow(self, h, d, r, rows_b, rest, step, angle):
        # position
        fraction = (self.plastic_rate * h).clamp(0.0, 1.0)
        error = r - self.rest_length
        delta = self._on(fraction * (error.abs() - self.plastic_threshold).clamp_min(0.0))
        flowing = delta > 0
        if bool(flowing.any()):
            axial = self.rest_length > 0
            zero = torch.zeros_like(delta)
            self.rest_length = self.rest_length + torch.where(axial, torch.sign(error) * delta, zero)
            move = torch.where(axial, zero, delta)[:, None] * d / r.clamp_min(EPS)[:, None]
            self.world = self.world + move                       # x_b moves towards x_a (d = x_a − x_b)
            self.ub = self.ub.clone()
            self.ub[:, 1:] += torch.linalg.solve(rows_b.transpose(1, 2), move[:, :, None])[:, :, 0]
            factor = torch.where(flowing, self.plastic_hardening ** fraction, torch.ones_like(delta))
            self.stiffness, self.damping = self.stiffness * factor, self.damping * factor.sqrt()
        # rotation
        if not bool(torch.isfinite(self.rot_plastic_threshold).any()):
            return
        fraction = (self.rot_plastic_rate * h).clamp(0.0, 1.0)
        delta = self._on(fraction * (angle - self.rot_plastic_threshold).clamp_min(0.0))
        flowing = delta > 0
        if bool(flowing.any()):
            turned = rest @ _fraction_of(step, delta / angle.clamp_min(EPS))
            self.rot_rest = torch.where(flowing[:, None, None], turned, self.rot_rest)
            factor = torch.where(flowing, self.rot_plastic_hardening ** fraction, torch.ones_like(delta))
            self.rot_stiffness, self.rot_damping = self.rot_stiffness * factor, self.rot_damping * factor.sqrt()


def coalesce(num_bodies, off_index, off_blocks):
    """Sum the blocks of repeated body pairs (dense assembly assigns, it does not add)."""
    if len(off_index) == 0:
        return off_index, off_blocks
    key = off_index[:, 0] * num_bodies + off_index[:, 1]
    uniq, inv = torch.unique(key, return_inverse=True)
    out = torch.zeros(len(uniq), 12, 12, dtype=off_blocks.dtype, device=off_blocks.device)
    out.index_add_(0, inv, off_blocks)
    return torch.stack([uniq // num_bodies, uniq % num_bodies], 1), out
