"""Vertex-level contact + friction from NeDO, projected to affine bodies (HANDOFF §3.2).

- Builds a NeDO *surface* `Model` from the bodies' world-space surface meshes with zero mass and zero
  cloth stiffness, so NeDO's `Energy` returns only contact + friction (its inertia / gravity /
  stretching / bending terms vanish identically).
- Replaces NeDO's topological contact filters by "same body": rigid bodies never self-collide.
- Adds an analytic static ground half-space y ≥ ground_y through NeDO's body-contact path (constant planes).
- `pair_hessian` evaluates NeDO's own pair geometry (`_resolve_cloth_pair`) in a Warp kernel and
  returns Gauss–Newton contact/friction data; `body_hessian_blocks` assembles J_aᵀ H J_b = (u_a u_bᵀ) ⊗ H.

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
from nedo.energy.kernels import _resolve_cloth_pair  # noqa: E402
from nedo.model import ModelBuilder  # noqa: E402
from nedo.state import BodyContact, ContactPairs, ContactSnapshot  # noqa: E402

from ..abd.bodies import AffineBodies  # noqa: E402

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
    dat_gamma: float = 0.85
    ground_y: float | None = 0.0     # None: no ground
    edge_eps: float = 1e-5


def _same_body_filters(faces: np.ndarray, edges: np.ndarray, vertex_body: np.ndarray):
    """Sorted int64 keys v*nf+f (vt) and ea*ne+eb (ee, both orders) for all same-body pairs."""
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
    return np.unique(np.concatenate(vt)), np.unique(np.concatenate(ee))


@wp.kernel(enable_backward=False)
def _pair_hessian_kernel(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    out_ids: wp.array[wp.vec4i], out_w: wp.array[wp.vec4], out_n: wp.array[wp.vec3],
    out_cn: wp.array[float], out_ct: wp.array[float],
):
    pair = wp.tid()
    vcount = vertices.shape[0]
    out_cn[pair] = 0.0
    out_ct[pair] = 0.0
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vcount, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
    out_ids[pair] = ids
    out_w[pair] = weights
    if not hit:
        return
    d = wp.length(separation)
    if d >= radius or d <= 0.0 or not wp.isfinite(d):
        return
    n = separation / d
    pen = radius - d
    load = stiffness * pen * pen / radius
    out_n[pair] = n
    out_cn[pair] = 2.0 * stiffness * pen / radius          # d²E/dd²  (Gauss–Newton along n)
    rel = wp.vec3(0.0)
    for c in range(4):
        rel += weights[c] * (x[ids[c]] - current[ids[c]])
    ut = rel - wp.dot(rel, n) * n
    s = wp.length(ut)
    lam = friction * load
    if s < epsilon:
        out_ct[pair] = lam * (2.0 - s / epsilon) / epsilon  # f1(s)/s for NeDO's smoothed friction
    else:
        out_ct[pair] = lam / s


class ContactBridge:
    def __init__(self, bodies: AffineBodies, q0: torch.Tensor, params: ContactParams, dt: float):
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
                                    bodies.vertex_body.cpu().numpy())
        self.model = replace(model,
                             vertex_triangle_filter=torch.as_tensor(vt, device=device),
                             edge_edge_filter=torch.as_tensor(ee, device=device))
        self.energy = Energy(self.model, self.solver_config)
        self.detector = Detector(self.model, self.solver_config)
        self.dat = DAT(self.model, query_radius=params.query_radius, gamma=params.dat_gamma)
        self.faces_i32 = self.model.faces.int().contiguous()
        self.edges_i32 = self.model.edges.int().contiguous()
        self.edge_body = bodies.vertex_body[self.model.edges[:, 0]]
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

    @torch.no_grad()
    def detect(self, x: torch.Tensor) -> ContactSnapshot:
        x = x.float().contiguous()
        pairs = self.detector.detect(x, self.params.query_radius, capture=False)
        return ContactSnapshot(x.clone(), pairs)

    # ---------------------------------------------------------------- energy / gradient (vertex level)

    @torch.no_grad()
    def value(self, x, x_start, snapshot: ContactSnapshot) -> float:
        x = x.float().contiguous()
        _, terms = self.energy.evaluate(x, x, x_start.float().contiguous(), self.ground,
                                        cloth_pairs=snapshot.contacts)
        return float(sum(terms[k] for k in CONTACT_TERMS))

    @torch.no_grad()
    def gradient(self, x, x_start, snapshot: ContactSnapshot) -> torch.Tensor:
        x = x.float().contiguous()
        return self.energy.gradient(x, x, x_start.float().contiguous(), self.ground,
                                    cloth_pairs=snapshot.contacts)

    # ---------------------------------------------------------------- Gauss–Newton Hessian data

    @torch.no_grad()
    def pair_hessian(self, x, x_start, snapshot: ContactSnapshot):
        """Per active pair: vertex ids (P,4), weights (P,4), normal (P,3), c_n, c_t (P,)."""
        x = x.float().contiguous()
        pairs = snapshot.contacts
        count = pairs.vertex_ids.numel() + pairs.edge_a.numel()
        dev = x.device
        ids = torch.zeros((count, 4), dtype=torch.int32, device=dev)
        w = torch.zeros((count, 4), device=dev)
        n = torch.zeros((count, 3), device=dev)
        cn = torch.zeros(count, device=dev)
        ct = torch.zeros(count, device=dev)
        if count:
            p = self.params
            wp.launch(_pair_hessian_kernel, dim=count, inputs=[
                wp.from_torch(x, dtype=wp.vec3), wp.from_torch(x_start.float().contiguous(), dtype=wp.vec3),
                wp.from_torch(self.faces_i32), wp.from_torch(self.edges_i32),
                wp.from_torch(pairs.vertex_ids), wp.from_torch(pairs.face_ids),
                wp.from_torch(pairs.edge_a), wp.from_torch(pairs.edge_b),
                p.radius, p.stiffness, p.friction, p.friction_eps * self.dt, p.edge_eps,
                wp.from_torch(ids, dtype=wp.vec4i), wp.from_torch(w, dtype=wp.vec4), wp.from_torch(n, dtype=wp.vec3),
                wp.from_torch(cn), wp.from_torch(ct)], device=str(dev))
        active = (cn > 0) | (ct > 0)
        return ids[active].long(), w[active], n[active], cn[active], ct[active]

    @torch.no_grad()
    def ground_hessian(self, x, x_start):
        """Per vertex Gauss–Newton data for the ground plane: (c_n, c_t) with normal = up."""
        p = self.params
        if p.ground_y is None:
            z = x.new_zeros(len(x))
            return z, z
        k = p.ground_stiffness if p.ground_stiffness is not None else p.stiffness
        gap = x[:, UP] - p.ground_y
        pen = (p.radius - gap).clamp_min(0)
        cn = 2 * k * pen / p.radius
        load = k * pen * pen / p.radius
        rel = x - x_start
        ut = rel.clone()
        ut[:, UP] = 0
        s = ut.norm(dim=1)
        eps = p.friction_eps * self.dt
        lam = p.friction * load
        ct = torch.where(s < eps, lam * (2 - s / eps) / eps, lam / s.clamp_min(1e-30))
        return cn, torch.where(pen > 0, ct, torch.zeros_like(ct))


def body_hessian_blocks(bodies: AffineBodies, x, x_start, bridge: ContactBridge, snapshot, *, dtype=None):
    """Gauss–Newton contact+friction Hessian reduced to bodies.

    Returns (diag (B,12,12), off_index (K,2) body pairs a<b, off_blocks (K,12,12) for H[a,b]).
    """
    dtype = dtype or bodies.u.dtype
    B = bodies.num_bodies
    dev = x.device
    eye = torch.eye(3, dtype=dtype, device=dev)
    diag = torch.zeros((B, 4, 3, 4, 3), dtype=dtype, device=dev)

    # ground: per vertex, H3 = c_n n nᵀ + c_t P_t, block (u uᵀ) ⊗ H3 on its body
    cn, ct = bridge.ground_hessian(x.to(dtype), x_start.to(dtype))
    up = torch.zeros(3, dtype=dtype, device=dev)
    up[UP] = 1
    nn_ = torch.outer(up, up)
    act = (cn > 0) | (ct > 0)
    if act.any():
        h3 = cn[act, None, None] * nn_ + ct[act, None, None] * (eye - nn_)
        u = bodies.u[act].to(dtype)
        blk = torch.einsum("vk,vl,vcd->vkcld", u, u, h3)
        diag.index_add_(0, bodies.vertex_body[act], blk)

    ids, w, n, cn, ct = bridge.pair_hessian(x, x_start, snapshot)
    off_index = torch.empty((0, 2), dtype=torch.long, device=dev)
    off_blocks = torch.empty((0, 12, 12), dtype=dtype, device=dev)
    if len(ids):
        w, n, cn, ct = w.to(dtype), n.to(dtype), cn.to(dtype), ct.to(dtype)
        nnT = n[:, :, None] * n[:, None, :]
        h3 = cn[:, None, None] * nnT + ct[:, None, None] * (eye - nnT)          # (P,3,3)
        u = bodies.u[ids].to(dtype)                                             # (P,4,4) corner, k
        bid = bodies.vertex_body[ids]                                           # (P,4)
        # contributions for every ordered corner pair (a, b): w_a w_b (u_a u_bᵀ) ⊗ h3
        wa = w[:, :, None] * w[:, None, :]                                      # (P,4,4)
        blocks = torch.einsum("pab,pak,pbl,pcd->pabkcld", wa, u, u, h3)         # (P,4,4,4,3,4,3)
        ba = bid[:, :, None].expand(-1, 4, 4).reshape(-1)
        bb = bid[:, None, :].expand(-1, 4, 4).reshape(-1)
        blocks = blocks.reshape(-1, 4, 3, 4, 3)
        same = ba == bb
        diag.index_add_(0, ba[same], blocks[same])
        lo = ba < bb
        key = ba[lo] * B + bb[lo]
        uniq, inv = torch.unique(key, return_inverse=True)
        off_blocks = torch.zeros((len(uniq), 4, 3, 4, 3), dtype=dtype, device=dev)
        off_blocks.index_add_(0, inv, blocks[lo])
        # H[b,a] = H[a,b]ᵀ: fold the (a>b) contributions in transposed
        hi = ba > bb
        key_t = bb[hi] * B + ba[hi]
        uniq_all, inv_all = torch.unique(torch.cat([key, key_t]), return_inverse=True)
        off_blocks = torch.zeros((len(uniq_all), 4, 3, 4, 3), dtype=dtype, device=dev)
        off_blocks.index_add_(0, inv_all[: len(key)], blocks[lo])
        off_blocks.index_add_(0, inv_all[len(key):], blocks[hi].permute(0, 3, 4, 1, 2))
        off_blocks = 0.5 * off_blocks.reshape(-1, 12, 12)  # each unordered pair was counted from both sides
        off_index = torch.stack([uniq_all // B, uniq_all % B], 1)
    return diag.reshape(B, 12, 12), off_index, off_blocks
