"""Vertex-level contact + friction from NeDO, projected to affine bodies (HANDOFF §3.2).

- Builds a NeDO *surface* `Model` from the bodies' world-space surface meshes with zero mass and zero
  cloth stiffness, so NeDO's `Energy` returns only contact + friction (its inertia / gravity /
  stretching / bending terms vanish identically).
- Replaces NeDO's topological contact filters by "same body": rigid bodies never self-collide.
- Adds an analytic static ground half-space y ≥ ground_y through NeDO's body-contact path (constant planes).
- NeDO supplies detection (pair lists) and DAT. The contact/friction value, gradient and Gauss–Newton
  Hessian are re-evaluated here in float64 with NeDO's formulas (`value32`/`gradient32` call NeDO's own
  float32 `Energy`; tests check the two agree). `body_hessian_blocks` assembles J_aᵀ H J_b = (u_a u_bᵀ) ⊗ H.
- The float64 terms run as Warp kernels (`pair_kernels.py`). `pair_state_torch`, `value_torch` and `gradient_torch`
  are the same formulas in PyTorch: the reference of the tests. The last two are also what runs after
  `set_deterministic`, since the kernels add up in no fixed order.

Topology is fixed per scene: every iteration rebuilds world vertices x = p + A x̄ into the same buffer
(this answers HANDOFF §11's question: NeDO's detector/energy/DAT accept that unchanged).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

_NEDO = Path(__file__).resolve().parents[2] / "third_party" / "nedo"
if str(_NEDO) not in sys.path:
    sys.path.insert(0, str(_NEDO))

from nedo.collision import DAT, Detector  # noqa: E402
from nedo.config import Material, PhysicsConfig, SolverConfig  # noqa: E402
from nedo.energy import Energy  # noqa: E402
from nedo.model import ModelBuilder  # noqa: E402
from nedo.state import BodyContact, ContactPairs, ContactSnapshot  # noqa: E402
from nedo.warp_utils import warp_stream  # noqa: E402

from ..abd.bodies import AffineBodies  # noqa: E402
from . import pair_kernels as K  # noqa: E402
from .pair_geometry import closest_point_edge_edge, closest_point_triangle  # noqa: E402

UP = 1
CONTACT_TERMS = ("body_contact", "body_friction", "cloth_contact", "cloth_friction")


@dataclass(frozen=True)
class ContactParams:
    radius: float = 0.002            # NeDO cloth/body contact radius r
    stiffness: float = 1000.0        # k in k·pen²/r (per vertex/pair)
    ground_stiffness: float | None = None  # defaults to `stiffness`
    friction: float = 0.6
    friction_eps: float = 0.01       # NeDO: slip ε = friction_eps · dt
    query_radius: float = 0.005
    query_growth: float = 1.0        # on steps with fast bodies the query radius may grow to this multiple (AbdProblem.begin_step)
    dat_gamma: float = 0.85
    ground_y: float | None = 0.0     # None: no ground
    edge_eps: float = 1e-5
    ee_mollifier: float = 1e-3       # IPC edge–edge mollifier ε× (relative to |e1|²|e2|²); 0 = off (NeDO)


def _same_body_filters(faces: np.ndarray, edges: np.ndarray, vertex_body: np.ndarray, no_collide=()):
    """Sorted int64 keys v*nf+f (vt) and ea*ne+eb (ee, both orders) for all same-body pairs, and for the
    body pairs in `no_collide` (bodies that never collide with each other, e.g. the two sides of a joint)."""
    nf, ne = len(faces), len(edges)
    face_body = vertex_body[faces[:, 0]]
    edge_body = vertex_body[edges[:, 0]]
    vt, ee = [], []
    for b in np.unique(vertex_body):
        verts = np.flatnonzero(vertex_body == b)
        fids = np.flatnonzero(face_body == b)
        eids = np.flatnonzero(edge_body == b)
        vt.append((verts[:, None] * nf + fids[None, :]).ravel())
        e = (eids[:, None] * ne + eids[None, :])
        ee.append(e[~np.eye(len(eids), dtype=bool)].ravel())
    for a, b in {(int(a), int(b)) for a, b in no_collide if a != b and min(a, b) >= 0}:
        for i, j in ((a, b), (b, a)):
            vt.append((np.flatnonzero(vertex_body == i)[:, None] * nf + np.flatnonzero(face_body == j)[None, :]).ravel())
            ee.append((np.flatnonzero(edge_body == i)[:, None] * ne + np.flatnonzero(edge_body == j)[None, :]).ravel())
    if len(no_collide):
        return np.unique(np.concatenate(vt)), np.unique(np.concatenate(ee))
    return _sorted_keys(vt), _sorted_keys(ee)


def _sorted_keys(blocks: list[np.ndarray]) -> np.ndarray:
    """Concatenate per-body key blocks into one ascending array.

    Bodies own disjoint vertices, faces and edges, so the keys are distinct by construction and only the
    order between blocks can be off (np.unique here was ~95% of the scene build time).
    """
    keys = np.concatenate(blocks)
    return keys if (keys[1:] > keys[:-1]).all() else np.sort(keys)


@dataclass
class PairState:
    """Active (penetrating) cross-body pairs at a configuration, all float64."""
    ids: torch.Tensor      # (P, 4) vertex ids: VT = (v, t0, t1, t2), EE = (a0, a1, b0, b1)
    w: torch.Tensor        # (P, 4) weights: separation = Σ_c w_c x_c
    n: torch.Tensor        # (P, 3) unit normal
    pen: torch.Tensor      # (P,) r − d > 0
    load: torch.Tensor     # (P,) m · k pen² / r  (normal force magnitude; m = edge–edge mollifier, 1 for VT)
    energy: torch.Tensor   # (P,) m · k pen³ / (3r)
    cn: torch.Tensor       # (P,) m · 2k pen / r  (Gauss–Newton normal stiffness)
    extra: torch.Tensor    # (P, 4, 3) energy_unmollified · ∂m/∂x_c  (zero for VT pairs)


@dataclass
class FrictionLag:
    """Frozen friction data (IPC-style lagging): contact points, normals and μ·load."""
    ids: torch.Tensor      # (P, 4)
    w: torch.Tensor        # (P, 4)
    n: torch.Tensor        # (P, 3)
    lam: torch.Tensor      # (P,) μ · load
    ground_lam: torch.Tensor | None   # (N,) μ · ground load per vertex


def _friction(lam, ut, eps):
    """NeDO's smoothed friction work for tangential slip vectors `ut`.

    Returns (work, force = ∂work/∂ut, H = ∂²work/∂ut², as (P,3,3) acting in the tangent plane given
    by the caller's projector: H = (f1/s)(I − t tᵀ) + f1' t tᵀ with the I applied by the caller).
    """
    slip = ut.norm(dim=1)
    ratio = (slip / eps).clamp(max=1.0)
    inside = slip < eps
    value = torch.where(inside, lam * slip * ratio * (1 - ratio / 3), lam * (slip - eps / 3))
    over = torch.where(inside, lam * (2 - ratio) / eps, lam / slip.clamp_min(1e-300))     # f1 / s
    curv = torch.where(inside, lam * (2 - 2 * ratio) / eps, torch.zeros_like(lam))        # f1'
    t = ut / slip.clamp_min(1e-300)[:, None]
    return value, over[:, None] * ut, over, curv, t


class ContactBridge:
    def __init__(self, bodies: AffineBodies, q0: torch.Tensor, params: ContactParams, dt: float, no_collide=()):
        wp.init()
        self.bodies = bodies
        self.params = params
        self.dt = dt
        device = q0.device
        rest = bodies.positions(q0).float().contiguous()
        physics = PhysicsConfig(
            dt=dt, gravity=0.0,
            body_contact_radius=params.radius,
            body_contact_stiffness=params.ground_stiffness if params.ground_stiffness is not None else params.stiffness,
            cloth_contact_radius=params.radius, cloth_contact_stiffness=params.stiffness,
            friction_eps=params.friction_eps,
        )
        self.solver_config = SolverConfig(
            cuda_graph=False, dat=True, query_radius=params.query_radius, dat_gamma=params.dat_gamma,
            edge_eps=params.edge_eps, filter_rings=1,
        )
        material = Material(density=0.0, tri_ke=0.0, tri_ka=0.0, edge_ke=0.0, friction=params.friction)
        model = ModelBuilder(rest, bodies.faces.to(device)).build(material, physics, filter_rings=1)
        vt, ee = _same_body_filters(model.faces.cpu().numpy(), model.edges.cpu().numpy(),
                                    bodies.vertex_body.cpu().numpy(), no_collide)
        self.model = replace(model,
                             vertex_triangle_filter=torch.as_tensor(vt, device=device),
                             edge_edge_filter=torch.as_tensor(ee, device=device))
        self.energy = Energy(self.model, self.solver_config)
        self.detector = Detector(self.model, self.solver_config)
        self.dat = DAT(self.model, query_radius=params.query_radius, gamma=params.dat_gamma)
        self.query_radius = params.query_radius      # current value, see `set_query_radius`
        self.faces_i32 = self.model.faces.int().contiguous()
        self.edges_i32 = self.model.edges.int().contiguous()
        self.edge_body = bodies.vertex_body[self.model.edges[:, 0]]
        e = self.model.edges.long()
        rest64 = bodies.positions(q0).double()
        self.edge_len2 = ((rest64[e[:, 1]] - rest64[e[:, 0]]) ** 2).sum(1)
        self.surface = K.Surface()
        self.surface.faces = wp.from_torch(self.faces_i32, dtype=wp.vec3i)
        self.surface.edges = wp.from_torch(self.edges_i32, dtype=wp.vec2i)
        self.surface.edge_len2 = wp.from_torch(self.edge_len2)
        self.surface.radius, self.surface.stiffness = params.radius, params.stiffness
        self.surface.mollifier = params.ee_mollifier
        self._candidates = (None, None)             # (snapshot, its pairs as kernel input)
        n = len(rest)
        if params.ground_y is not None:
            pts = torch.zeros((n, 1, 3), device=device)
            pts[..., UP] = params.ground_y
            nrm = torch.zeros((n, 1, 3), device=device)
            nrm[..., UP] = 1.0
            self.ground = BodyContact(pts[:, 0], pts[:, 0] * 0, torch.zeros(n, dtype=torch.int32, device=device),
                                      pts[:, 0] * 0, nrm[:, 0], torch.zeros(n, device=device),
                                      pts, pts * 0, nrm)
        else:
            self.ground = None

    # ---------------------------------------------------------------- detection

    def set_query_radius(self, radius: float):
        """Detection distance for the next `detect`; the truncation's trust ball (γ·radius/2) follows it."""
        self.query_radius = self.dat.query_radius = float(radius)

    @torch.no_grad()
    def detect(self, x: torch.Tensor) -> ContactSnapshot:
        x = x.float().contiguous()
        pairs = self.detector.detect(x, self.query_radius, capture=False)
        return ContactSnapshot(x.clone(), pairs)

    # ---------------------------------------------------------------- NeDO's own float32 evaluation

    @torch.no_grad()
    def value32(self, x, x_start, snapshot: ContactSnapshot) -> float:
        """Contact + friction energy from NeDO's `Energy` (float32). Cross-check only."""
        x = x.float().contiguous()
        _, terms = self.energy.evaluate(x, x, x_start.float().contiguous(), self.ground,
                                        cloth_pairs=snapshot.contacts)
        return float(sum(terms[k] for k in CONTACT_TERMS))

    @torch.no_grad()
    def gradient32(self, x, x_start, snapshot: ContactSnapshot) -> torch.Tensor:
        x = x.float().contiguous()
        return self.energy.gradient(x, x, x_start.float().contiguous(), self.ground,
                                    cloth_pairs=snapshot.contacts)

    # ---------------------------------------------------------------- float64 evaluation (same formulas)

    @property
    def _k_ground(self) -> float:
        p = self.params
        return p.ground_stiffness if p.ground_stiffness is not None else p.stiffness

    def _launch(self, kernel, dim: int, inputs):
        """Run a kernel on PyTorch's own CUDA stream, so it keeps its place among the PyTorch calls around it."""
        device = self.edge_len2.device
        with wp.ScopedStream(warp_stream(device), sync_enter=False, sync_exit=False):
            wp.launch(kernel, dim, inputs=inputs, device=wp.device_from_torch(device))

    def candidates(self, snapshot: ContactSnapshot) -> K.Candidates:
        if self._candidates[0] is not snapshot:
            c, cand = snapshot.contacts, K.Candidates()
            cand.vertex, cand.face, cand.edge_a, cand.edge_b = (wp.from_torch(t.int().contiguous()) for t in c.tensors())
            cand.vt = len(c.vertex_ids)
            self._candidates = (snapshot, cand)
        return self._candidates[1]

    @torch.no_grad()
    def pair_state(self, x, snapshot: ContactSnapshot) -> PairState:
        """The active pairs, in the order of the snapshot (repeatable bit for bit)."""
        x = x.double().contiguous()
        cand, wx = self.candidates(snapshot), wp.from_torch(x, dtype=wp.vec3d)
        count = len(snapshot.contacts.vertex_ids) + len(snapshot.contacts.edge_a)
        flag = torch.zeros(count, dtype=torch.bool, device=x.device)
        if count:
            self._launch(K.mark_active, count, [self.surface, cand, wx, wp.from_torch(flag)])
        index = flag.nonzero().flatten()
        n = len(index)
        new = lambda *shape, dtype=torch.float64: torch.empty((n, *shape), dtype=dtype, device=x.device)  # noqa: E731
        st = PairState(new(4, dtype=torch.int64), new(4), new(3), new(), new(), new(), new(), new(4, 3))
        if n:
            f = wp.from_torch
            self._launch(K.write_states, n, [self.surface, cand, wx, f(index), f(st.ids), f(st.w, dtype=wp.vec4d),
                                             f(st.n, dtype=wp.vec3d), f(st.pen), f(st.load), f(st.energy), f(st.cn),
                                             f(st.extra, dtype=wp.vec3d)])
        return st

    @torch.no_grad()
    def pair_state_torch(self, x, snapshot: ContactSnapshot) -> PairState:
        """`pair_state` in PyTorch: the reference for the kernels."""
        x = x.double()
        c = snapshot.contacts
        faces, edges = self.model.faces.long(), self.model.edges.long()
        ids_vt = torch.cat([c.vertex_ids.long()[:, None], faces[c.face_ids.long()]], 1)
        ids_ee = torch.cat([edges[c.edge_a.long()], edges[c.edge_b.long()]], 1)
        pv = x[ids_vt]
        bary = closest_point_triangle(pv[:, 0], pv[:, 1], pv[:, 2], pv[:, 3])
        w_vt = torch.cat([torch.ones_like(bary[:, :1]), -bary], 1)
        pe = x[ids_ee]
        s, t = closest_point_edge_edge(pe[:, 0], pe[:, 1], pe[:, 2], pe[:, 3])
        w_ee = torch.stack([1 - s, s, t - 1, -t], 1)
        ids, w = torch.cat([ids_vt, ids_ee]), torch.cat([w_vt, w_ee])
        sep = (w[:, :, None] * x[ids]).sum(1)
        d = sep.norm(dim=1)
        r = self.params.radius
        # IPC mollifier for edge–edge pairs: the distance between parallel edges has a kink under relative
        # rotation (non-unique closest points), so m(c) → 0 smoothly as c = |e1 × e2|² → 0; in such
        # configurations the vertex–triangle pairs carry the contact.
        m = torch.ones(len(ids), dtype=torch.float64, device=x.device)
        dm = torch.zeros((len(ids), 4, 3), dtype=torch.float64, device=x.device)
        if self.params.ee_mollifier > 0 and len(ids_ee):
            e1, e2 = pe[:, 1] - pe[:, 0], pe[:, 3] - pe[:, 2]
            cr = torch.linalg.cross(e1, e2)
            cc = (cr * cr).sum(1)
            lim = self.params.ee_mollifier * self.edge_len2[c.edge_a.long()] * self.edge_len2[c.edge_b.long()]
            z = (cc / lim).clamp(max=1.0)
            m[len(ids_vt):] = z * (2 - z)
            dz = torch.where(cc < lim, (2 - 2 * z) / lim, torch.zeros_like(z))[:, None]
            d1 = 2 * torch.linalg.cross(e2, cr) * dz           # ∂m/∂e1
            d2 = 2 * torch.linalg.cross(cr, e1) * dz           # ∂m/∂e2
            dm[len(ids_vt):] = torch.stack([-d1, d1, -d2, d2], 1)
        act = (d < r) & (d > 0)
        ids, w, sep, d, m, dm = ids[act], w[act], sep[act], d[act], m[act], dm[act]
        pen = r - d
        k = self.params.stiffness
        raw = k * pen ** 3 / (3 * r)
        return PairState(ids, w, sep / d[:, None], pen, m * k * pen * pen / r, m * raw,
                         m * 2 * k * pen / r, raw[:, None, None] * dm)

    def _ground_state(self, x):
        p = self.params
        pen = (p.radius - (x[:, UP] - p.ground_y)).clamp_min(0)
        return pen, self._k_ground * pen * pen / p.radius

    @torch.no_grad()
    def friction_lag(self, x, snapshot: ContactSnapshot, state: PairState | None = None) -> FrictionLag:
        """Freeze friction data at x. Called once per time step for lagged friction, or per evaluation
        (lag=None in value/gradient) to reproduce NeDO's current-load friction."""
        st = state if state is not None else self.pair_state(x, snapshot)
        mu = self.params.friction
        ground = mu * self._ground_state(x.double())[1] if self.params.ground_y is not None else None
        return FrictionLag(st.ids, st.w, st.n, mu * st.load, ground)

    def _friction_eval(self, lag: FrictionLag, x, x_start):
        """(pair slip terms, ground slip terms), each the tuple returned by `_friction`."""
        eps = self.params.friction_eps * self.dt
        rel = (lag.w[:, :, None] * (x[lag.ids] - x_start[lag.ids])).sum(1)
        ut = rel - (rel * lag.n).sum(1, keepdim=True) * lag.n
        pair = _friction(lag.lam, ut, eps)
        ground = None
        if lag.ground_lam is not None:
            ug = x - x_start
            ug[:, UP] = 0
            ground = _friction(lag.ground_lam, ug, eps)
        return pair, ground

    def _sum(self, x, xs, snapshot: ContactSnapshot, lag: FrictionLag | None, want_gradient: bool):
        """(1,) contact + friction energy, or its (N, 3) vertex gradient."""
        lag = lag if lag is not None else self.friction_lag(x, snapshot)
        p, eps = self.params, self.params.friction_eps * self.dt
        x, xs = x.contiguous(), xs.contiguous()
        out = torch.zeros((len(x), 3) if want_gradient else 1, dtype=torch.float64, device=x.device)
        f, V = wp.from_torch, wp.vec3d
        wx, wxs = f(x, dtype=V), f(xs, dtype=V)
        sums = [want_gradient, None, f(out, dtype=V)] if want_gradient else [want_gradient, f(out), None]
        pairs = len(snapshot.contacts.vertex_ids) + len(snapshot.contacts.edge_a)
        if pairs:
            self._launch(K.add_pairs, pairs, [self.surface, self.candidates(snapshot), wx, *sums])
        if len(lag.ids):
            self._launch(K.add_friction, len(lag.ids), [f(lag.ids), f(lag.w, dtype=wp.vec4d), f(lag.n, dtype=V), f(lag.lam),
                                                        eps, wx, wxs, *sums])
        if lag.ground_lam is not None:
            self._launch(K.add_ground, len(x), [wx, wxs, f(lag.ground_lam), p.ground_y, p.radius, self._k_ground, eps, UP, *sums])
        return out

    @torch.no_grad()
    def value(self, x, x_start, snapshot: ContactSnapshot, lag: FrictionLag | None = None) -> float:
        if torch.are_deterministic_algorithms_enabled():
            return self.value_torch(x, x_start, snapshot, lag)
        return float(self._sum(x.double(), x_start.double(), snapshot, lag, False))

    @torch.no_grad()
    def gradient(self, x, x_start, snapshot: ContactSnapshot, lag: FrictionLag | None = None) -> torch.Tensor:
        """(N, 3) float64 vertex gradient: −load·n per pair plus friction at the lagged (or, with
        lag=None, current-but-held-fixed, as NeDO) load."""
        if torch.are_deterministic_algorithms_enabled():
            return self.gradient_torch(x, x_start, snapshot, lag)
        return self._sum(x.double(), x_start.double(), snapshot, lag, True)

    @torch.no_grad()
    def value_torch(self, x, x_start, snapshot: ContactSnapshot, lag: FrictionLag | None = None) -> float:
        x, xs = x.double(), x_start.double()
        st = self.pair_state(x, snapshot)
        lag = lag if lag is not None else self.friction_lag(x, snapshot, st)
        pair, ground = self._friction_eval(lag, x, xs)
        total = st.energy.sum() + pair[0].sum()
        if self.params.ground_y is not None:
            pen, load = self._ground_state(x)
            total = total + (load * pen / 3).sum() + ground[0].sum()
        return float(total)

    @torch.no_grad()
    def gradient_torch(self, x, x_start, snapshot: ContactSnapshot, lag: FrictionLag | None = None) -> torch.Tensor:
        x, xs = x.double(), x_start.double()
        st = self.pair_state(x, snapshot)
        lag = lag if lag is not None else self.friction_lag(x, snapshot, st)
        pair, ground = self._friction_eval(lag, x, xs)
        g = torch.zeros((len(x), 3), dtype=torch.float64, device=x.device)
        g.index_add_(0, st.ids.reshape(-1),
                     (-(st.w * st.load[:, None])[:, :, None] * st.n[:, None, :] + st.extra).reshape(-1, 3))
        g.index_add_(0, lag.ids.reshape(-1), (lag.w[:, :, None] * pair[1][:, None, :]).reshape(-1, 3))
        if self.params.ground_y is not None:
            g = g + ground[1]
            g[:, UP] -= self._ground_state(x)[1]
        return g

    # ---------------------------------------------------------------- Hessian data

    @torch.no_grad()
    def hessian_terms(self, x, x_start, snapshot: ContactSnapshot, lag: FrictionLag | None = None, *,
                      secant_friction: bool = False):
        """Pair terms (ids (P,4), w (P,4), H3 (P,3,3)) and per-vertex ground H3 (N,3,3) or None.

        Normal part: Gauss–Newton, c_n n nᵀ with c_n = 2k·pen/r (drops the curvature of the distance
        function, PSD). Friction part: exact Hessian of the lagged friction work, PSD. It is zero along the slip
        of a sliding contact, so a Newton step there overshoots by far; `secant_friction` uses force / slip in
        every tangential direction instead, an upper bound of the work around x (it equals the work at x and
        lies above it elsewhere), so the step it gives cannot overshoot.
        """
        x, xs = x.double(), x_start.double()
        p = self.params
        eye = torch.eye(3, dtype=torch.float64, device=x.device)
        st = self.pair_state(x, snapshot)
        lag = lag if lag is not None else self.friction_lag(x, snapshot, st)
        pair, ground = self._friction_eval(lag, x, xs)

        def friction_h3(terms, n):
            _, _, over, curv, t = terms
            curv = over if secant_friction else curv
            proj = eye - n[..., :, None] * n[..., None, :]
            tt = t[:, :, None] * t[:, None, :]
            return over[:, None, None] * (proj - tt) + curv[:, None, None] * tt

        h_n = st.cn[:, None, None] * (st.n[:, :, None] * st.n[:, None, :])
        ids = torch.cat([st.ids, lag.ids])
        w = torch.cat([st.w, lag.w])
        h3 = torch.cat([h_n, friction_h3(pair, lag.n)])
        vertex_h3 = None
        if p.ground_y is not None:
            up = torch.zeros(3, dtype=torch.float64, device=x.device)
            up[UP] = 1.0
            pen, _ = self._ground_state(x)
            vertex_h3 = (2 * self._k_ground * pen / p.radius)[:, None, None] * torch.outer(up, up) \
                + friction_h3(ground, up.expand(len(x), 3))
        return ids, w, h3, vertex_h3


def body_hessian_blocks(bodies: AffineBodies, x, x_start, bridge: ContactBridge, snapshot, lag=None, *, dtype=None,
                        diagonal_only: bool = False, chunk: int = 8192, secant_friction: bool = False):
    """Contact + friction Hessian reduced to bodies: J_aᵀ H3 J_b = (u_a u_bᵀ) ⊗ H3.

    Returns (diag (B,12,12), off_index (K,2) body pairs a<b, off_blocks (K,12,12) for H[a,b]).
    `diagonal_only`: the per-body blocks alone (empty off-diagonals), accumulated `chunk` contact pairs at a
    time. The full version holds 16 blocks of 144 numbers per pair at once, which runs a 12 GB card out of
    memory on the packed training batches. `secant_friction`: see `ContactBridge.hessian_terms`.
    """
    dtype = dtype or bodies.u.dtype
    B = bodies.num_bodies
    dev = x.device
    diag = torch.zeros((B, 4, 3, 4, 3), dtype=dtype, device=dev)
    ids, w, h3, vertex_h3 = bridge.hessian_terms(x, x_start, snapshot, lag, secant_friction=secant_friction)

    if vertex_h3 is not None:
        act = vertex_h3.abs().amax(dim=(1, 2)) > 0
        if act.any():
            u = bodies.u[act].to(dtype)
            diag.index_add_(0, bodies.vertex_body[act], torch.einsum("vk,vl,vcd->vkcld", u, u, vertex_h3[act].to(dtype)))

    off_index = torch.empty((0, 2), dtype=torch.long, device=dev)
    off_blocks = torch.empty((0, 12, 12), dtype=dtype, device=dev)
    if len(ids) and diagonal_only:
        for lo in range(0, len(ids), chunk):
            sl = slice(lo, lo + chunk)
            u = bodies.u[ids[sl]].to(dtype)
            bid = bodies.vertex_body[ids[sl]]
            wa = (w[sl, :, None] * w[sl, None, :]).to(dtype) * (bid[:, :, None] == bid[:, None, :])
            # corner pairs on the same body only; summed over the second corner before scattering
            blocks = torch.einsum("pab,pak,pbl,pcd->pakcld", wa, u, u, h3[sl].to(dtype))
            diag.index_add_(0, bid.reshape(-1), blocks.reshape(-1, 4, 3, 4, 3))
    elif len(ids):
        u = bodies.u[ids].to(dtype)                                             # (P, corner, 4)
        bid = bodies.vertex_body[ids]                                           # (P, corner)
        wa = (w[:, :, None] * w[:, None, :]).to(dtype)
        blocks = torch.einsum("pab,pak,pbl,pcd->pabkcld", wa, u, u, h3.to(dtype)).reshape(-1, 4, 3, 4, 3)
        ba = bid[:, :, None].expand(-1, 4, 4).reshape(-1)
        bb = bid[:, None, :].expand(-1, 4, 4).reshape(-1)
        same = ba == bb
        diag.index_add_(0, ba[same], blocks[same])
        lo = ba < bb                                                            # H[a, b] for a < b
        if lo.any():
            uniq, inv = torch.unique(ba[lo] * B + bb[lo], return_inverse=True)
            off = torch.zeros((len(uniq), 4, 3, 4, 3), dtype=dtype, device=dev)
            off.index_add_(0, inv, blocks[lo])
            off_blocks = off.reshape(-1, 12, 12)
            off_index = torch.stack([uniq // B, uniq % B], 1)
    return diag.reshape(B, 12, 12), off_index, off_blocks
