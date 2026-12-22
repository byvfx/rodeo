"""One implicit-Euler step of affine body dynamics as an optimization problem (HANDOFF §3.1).

    E(q) = 1/(2h²) ‖q − q̃‖²_M + g Σ m_b p_b,y + Σ κ V_b ‖A_bᵀA_b − I‖² + Ψ_contact(x(q)) + D_friction(x(q))
           + Σ V_constraint(q)        (optional: `rodeo.constraints.anchor`, `joint`)

(= the incremental potential divided by h², the same scaling NeDO uses, so its contact terms plug in
unchanged). Body-space terms are evaluated in float64; NeDO's contact kernels run in float32 on the
world-space surface vertices and are reduced with Jᵀ.

Note on friction: NeDO's friction force uses the current normal load, contact point and normal, but
its gradient holds the load fixed, so that force field is not the gradient of any energy and has kinks
wherever a closest point changes feature (exact Newton 2-cycles on a resting stack, see EXPERIMENTS.md).
By default friction is therefore lagged as in IPC: μ·load, normal and contact point are frozen at the
step start, which makes E a true potential. `lagged_friction=False` reproduces NeDO's field.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..abd import energy_inertia as EI
from ..abd import energy_orth as EO
from ..abd.bodies import AffineBodies
from ..constraints.anchor import ConstraintSet, coalesce
from ..constraints.joint import JointSet
from ..contact.nedo_bridge import ContactBridge, ContactParams, ContactSnapshot, body_hessian_blocks
from ..contact.truncation import Truncation, truncate


@dataclass(frozen=True)
class AbdParams:
    dt: float = 1 / 120
    gravity: float = 9.81
    kappa: float = 1.0e8            # orthogonality stiffness κ [Pa] (ABD paper: 1e8 for "rigid")
    lagged_friction: bool = True    # freeze μ·load, normal and contact point at the step start (IPC)
    contact: ContactParams = field(default_factory=ContactParams)
    # Two bodies held together by glue that breaks before it deforms this much [m] are not checked for contact
    # with each other while the glue holds (0: every pair is checked). See `AbdProblem.held_pairs`.
    glued_gap: float = 0.0


class AbdProblem:
    def __init__(self, bodies: AffineBodies, q0: torch.Tensor, params: AbdParams,
                 constraints: ConstraintSet | None = None, joints: JointSet | None = None, no_collide=(), gears=None, switches=None, release=None,
                 animation=None, field=None, weld=None):
        self.bodies = bodies
        self.constraints = constraints      # glue, springs (Phase 3); state changes in `end_step`
        self.joints = joints                # cone twist, slider (`rodeo.constraints.joint`)
        self.gears = gears                  # `rodeo.constraints.gear.GearSet`
        self.switches = switches            # `rodeo.constraints.switch.Switches`: successors of broken constraints
        # `rodeo.constraints.switch.Release`s (one or a list): constraints broken at set times
        self.release = [] if release is None else list(release) if isinstance(release, (list, tuple)) else [release]
        self.weld = weld                    # `rodeo.constraints.weld.WeldSet`: glue made on contact at a set time
        self.extra = [c for c in (constraints, joints, gears, weld) if c is not None]
        self.animation = animation          # `rodeo.constraints.animation.AnimationSet`: bodies following keyed poses
        self.field = field                  # `rodeo.constraints.field.FieldSet`: bodies pulled toward moving targets
        self.terms = self.extra + [t for t in (animation, field) if t is not None]    # every added energy
        self.body_impulse = None            # (B,) contact impulse of the last step [N·s], when constraints ask for it
        self.params = params
        self.dtype = q0.dtype
        self.bridge = ContactBridge(bodies, q0, params.contact, params.dt, no_collide)   # no_collide: (a, b) body pairs
        self.free = (~bodies.static).to(self.dtype)[:, None, None]
        self.kv = params.kappa * bodies.volume.to(self.dtype)
        self.m4 = bodies.m4.to(self.dtype)
        self.mass = bodies.mass.to(self.dtype)
        self.q_start = None
        self.q_tilde = None
        self.x_start = None
        self.snapshot = None
        self.lag = None
        self.coupling = None
        self.counters = {"gradient": 0, "value": 0, "hessian": 0, "detect": 0}
        self.holds = self._holding_constraints(q0, params.glued_gap)
        if self.holds is not None:
            vb = bodies.vertex_body.long()
            self._face_body = vb[self.bridge.faces_i32[:, 0].long()]
            self._edge_body = self.bridge.edge_body.long()

    @torch.no_grad()
    def _holding_constraints(self, q0: torch.Tensor, gap: float):
        """(K,) bool: the constraints that keep their two bodies apart by themselves, or None.

        Fractured pieces start a gap apart (`rodeo.io.scene.inset`). A zero-length glue bond with no plastic flow
        breaks once it stretches or compresses by strength/stiffness, or turns by the angle whose torque is its
        torque strength; while it holds, its two bodies stay within that of their start pose. Where that is less
        than `gap` they cannot reach each other, and checking them for contact only costs: the truncation then
        limits each one's move towards its neighbour to a part of the gap, though both move together, so a
        fast glued object needs tens of Newton iterations a step, and a gap pressed shut by an impact stops it
        (EXPERIMENTS.md 2026-12-21)."""
        cs = self.constraints
        if not gap > 0 or cs is None or not len(cs):
            return None
        x, vb = self.bodies.positions(q0), self.bodies.vertex_body.long()
        centre = torch.zeros(self.bodies.num_bodies, 3, dtype=x.dtype, device=x.device).index_add_(0, vb, x)
        centre /= torch.bincount(vb, minlength=self.bodies.num_bodies).clamp_min(1)[:, None].to(x.dtype)
        radius = torch.zeros(self.bodies.num_bodies, dtype=x.dtype, device=x.device)
        radius.scatter_reduce_(0, vb, (x - centre[vb]).norm(dim=1), reduce="amax")
        a, b = cs.body_a, cs.body_b
        reach = torch.maximum(radius[a], radius[b.clamp_min(0)]).to(cs.stiffness.dtype)
        stretch = cs.strength / cs.stiffness.clamp_min(1e-300)
        sine = cs.rot_strength / (2.0 * cs.rot_stiffness).clamp_min(1e-300)    # torque 2 k_rot sin θ, see `update`
        holds = ((b >= 0) & (a != b) & (cs.rest_length == 0) & (cs.stiffness > 0)
                 & torch.isinf(cs.plastic_threshold) & torch.isinf(cs.rot_plastic_threshold)
                 & (stretch <= gap) & (sine.clamp(max=1.0) * reach <= gap))
        return holds if bool(holds.any()) else None

    @torch.no_grad()
    def held_pairs(self) -> torch.Tensor | None:
        """(B·B,) bool over keys min·B + max: body pairs held by an active constraint of `holds`, and by no other
        active constraint (a spring between the same two bodies still lets them collide)."""
        cs, B = self.constraints, self.bodies.num_bodies
        two = cs.active & (cs.body_b >= 0) & (cs.body_a != cs.body_b)
        if not bool((two & self.holds).any()):
            return None
        key = torch.minimum(cs.body_a, cs.body_b).long() * B + torch.maximum(cs.body_a, cs.body_b).long()
        held = torch.zeros(B * B, dtype=torch.bool, device=key.device)
        held[key[two & self.holds]] = True
        held[key[two & ~self.holds]] = False
        return held

    @torch.no_grad()
    def begin_step(self, q: torch.Tensor, v: torch.Tensor):
        """Set the step's inertial target q̃ = q + h v (gravity lives in the energy) and detect contacts."""
        self.q_start = q.clone()
        self.q_tilde = q + self.params.dt * v * self.free
        self.x_start = self.bodies.positions(q)
        c = self.params.contact
        if c.query_growth > 1.0:
            # A truncated move stays inside a ball of γ·query_radius/2 around the last detection, so at the
            # base radius a body covers a few mm per iteration, in contact or not. Size the ball to this
            # step's predicted travel (with 10 % to spare), up to query_growth × the base radius.
            travel = float((self.bodies.positions(self.q_tilde) - self.x_start).norm(dim=1).max())
            self.bridge.set_query_radius(min(max(c.query_radius, 2.2 * travel / c.dat_gamma),
                                             c.query_growth * c.query_radius))
        for extra in self.terms:
            extra.begin_step(q)
        self.refresh(q)
        self.lag = (self.bridge.friction_lag(self.x_start, self.snapshot)
                    if self.params.lagged_friction else None)

    @torch.no_grad()
    def refresh(self, q: torch.Tensor):
        self.snapshot = self.bridge.detect(self.bodies.positions(q))
        self.counters["detect"] += 1
        held = self.held_pairs() if self.holds is not None else None
        if held is not None:
            c, B, vb = self.snapshot.contacts, self.bodies.num_bodies, self.bodies.vertex_body.long()
            key = lambda i, j: torch.minimum(i, j) * B + torch.maximum(i, j)  # noqa: E731
            vt = ~held[key(vb[c.vertex_ids.long()], self._face_body[c.face_ids.long()])]
            ee = ~held[key(self._edge_body[c.edge_a.long()], self._edge_body[c.edge_b.long()])]
            self.snapshot = ContactSnapshot(self.snapshot.reference, c.select(vt, ee))

    @torch.no_grad()
    def end_step(self, q: torch.Tensor) -> torch.Tensor:
        cs = self.constraints
        if cs is not None and cs.wants_impact:
            # contact (and friction) force on every vertex at the end state; its size summed per body, times h
            gx = self.bridge.gradient(self.bodies.positions(q), self.x_start, self.snapshot, self.lag)
            self.body_impulse = torch.zeros(self.bodies.num_bodies, dtype=self.dtype, device=q.device)
            self.body_impulse.index_add_(0, self.bodies.vertex_body, gx.norm(dim=1).to(self.dtype) * self.params.dt)
        for extra in self.extra:
            broke = (extra.update(q, self.params.dt, self.body_impulse) if extra is cs and self.body_impulse is not None
                     else extra.update(q, self.params.dt))
            self.counters["broken"] = self.counters.get("broken", 0) + broke
        if self.animation is not None:
            self.counters["released"] = self.counters.get("released", 0) + self.animation.update(q, self.params.dt)
        if self.field is not None:
            self.field.update(q, self.params.dt)
        for release in self.release:
            self.counters["timed_breaks"] = self.counters.get("timed_breaks", 0) + release.apply()
        if self.switches is not None:
            self.counters["switched"] = self.counters.get("switched", 0) + self.switches.apply(q)
        if self.weld is not None:
            self.counters["welded"] = self.counters.get("welded", 0) + self.weld.weld(q, self.bodies, self.bridge, self.snapshot)
        return (q - self.q_start) / self.params.dt

    # ---------------------------------------------------------------- objective

    @torch.no_grad()
    def value(self, q: torch.Tensor) -> float:
        self.counters["value"] += 1
        p = self.params
        body = (EI.inertia_value(q, self.q_tilde, self.m4, p.dt) + EI.gravity_value(q, self.mass, p.gravity)
                + EO.orth_value(q, self.kv))
        for extra in self.terms:
            body = body + extra.value(q, p.dt)
        return float(body) + self.bridge.value(self.bodies.positions(q), self.x_start, self.snapshot, self.lag)

    @torch.no_grad()
    def gradient(self, q: torch.Tensor) -> torch.Tensor:
        self.counters["gradient"] += 1
        p = self.params
        g = (EI.inertia_gradient(q, self.q_tilde, self.m4, p.dt) + EI.gravity_gradient(q, self.mass, p.gravity)
             + EO.orth_gradient(q, self.kv))
        for extra in self.terms:
            g = g + extra.gradient(q, p.dt)
        gx = self.bridge.gradient(self.bodies.positions(q), self.x_start, self.snapshot, self.lag)
        return (g + self.bodies.reduce(gx.to(self.dtype))) * self.free

    @torch.no_grad()
    def hessian_blocks(self, q: torch.Tensor, *, psd: bool = True, secant_friction: bool = False):
        """(diag (B,12,12), off_index (K,2) with a<b, off_blocks (K,12,12)): Gauss–Newton for contact.
        `secant_friction`: see `ContactBridge.hessian_terms`."""
        self.counters["hessian"] += 1
        p = self.params
        orth = EO.orth_hessian(q, self.kv)
        if psd:
            orth = EO.project_psd(orth)
        diag = EI.inertia_hessian(self.m4, p.dt) + orth
        cd, off_i, off_b = body_hessian_blocks(self.bodies, self.bodies.positions(q), self.x_start,
                                               self.bridge, self.snapshot, self.lag, dtype=self.dtype,
                                               secant_friction=secant_friction)
        diag = diag + cd
        for extra in self.terms:
            kd, k_i, k_b = extra.hessian(q, p.dt, psd=psd)
            diag = diag + kd
            off_i, off_b = coalesce(self.bodies.num_bodies, torch.cat([off_i, k_i]), torch.cat([off_b, k_b]))
        static = self.bodies.static
        if static.any():
            eye = torch.eye(12, dtype=self.dtype, device=q.device)
            diag[static] = eye
            if len(off_i):
                keep = ~(static[off_i[:, 0]] | static[off_i[:, 1]])
                off_i, off_b = off_i[keep], off_b[keep]
        self.coupling = off_i           # coupled body pairs of the last Hessian (for `coupled_groups`)
        return diag, off_i, off_b

    @torch.no_grad()
    def diagonal_blocks(self, q: torch.Tensor) -> torch.Tensor:
        """Per-body blocks (B,12,12) of `hessian_blocks` alone, without building the off-diagonal ones."""
        self.counters["hessian"] += 1
        p = self.params
        diag = EI.inertia_hessian(self.m4, p.dt) + EO.project_psd(EO.orth_hessian(q, self.kv))
        diag = diag + body_hessian_blocks(self.bodies, self.bodies.positions(q), self.x_start, self.bridge,
                                          self.snapshot, self.lag, dtype=self.dtype, diagonal_only=True)[0]
        for extra in self.terms:
            diag = diag + extra.hessian(q, p.dt, psd=True)[0]
        static = self.bodies.static
        if static.any():
            diag[static] = torch.eye(12, dtype=self.dtype, device=q.device)
        return diag

    @property
    def conservative(self) -> bool:
        """Whether `gradient` is the gradient of `value` (not so with NeDO's own friction, see above)."""
        return self.params.lagged_friction

    @staticmethod
    def residual(g: torch.Tensor) -> float:
        return float(g.norm())

    @property
    def force_scale(self) -> float:
        """‖gravity gradient‖ = g·‖m‖₂ over free bodies: the natural absolute scale for the residual.

        A step that starts at rest has ‖∇E(q_0)‖ ≈ 0, so "relative to the first iterate" is meaningless
        there; solvers stop at rel_tol · max(‖∇E(q_0)‖, force_scale).
        """
        return float(self.params.gravity * (self.mass * self.free[:, 0, 0]).norm())

    # ---------------------------------------------------------------- feasible updates

    @torch.no_grad()
    def truncate(self, q: torch.Tensor, dq: torch.Tensor) -> Truncation:
        return truncate(self.bodies, self.bridge, self.snapshot, q, dq * self.free)

    @torch.no_grad()
    def apply(self, q: torch.Tensor, dq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Truncated update with snapshot refresh. Returns (q_new, alpha per body)."""
        res = self.truncate(q, dq)
        if res.needs_refresh:
            self.refresh(res.q)
        return res.q, res.alpha
