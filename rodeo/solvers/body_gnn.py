"""Per-step solver around the trained body network (HANDOFF §3.4 B). Used for inference and for training.

One iteration, for the three kinds of body:

- in contact (a contact candidate with another body, or within the query radius of the ground): the
  network proposes a rigid move (translation, exact rotation) and the stiff stretch block takes its own
  Newton step (`rigid_basis.stretch_step`);
- isolated (no candidate at all): the body's energy is inertia + gravity + orthogonality, with no coupling
  to anything, so it takes an exact per-body Newton step (12×12, closed-form Hessian); the network is
  not asked;
- static: not moved.

Every update goes through the body-level DAT truncation, like every other solver here. There is no line
search and no energy evaluation. At the start of a time step the bodies in contact are moved (truncated)
to the inertial target q̃ = q + h v; at rest that is no move at all.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from ..abd import energy_inertia as EI
from ..abd import energy_orth as EO
from ..nn.body_gnn import BodyGNN, BodyGraph, BodyHistory, build_graph
from ..nn.rigid_basis import rigid_update, split_gradient, stretch_step, stretch_step_coupled
from .common import SolveLog, now
from .problem import AbdProblem

UP = 1


@dataclass
class Structure:
    """What depends on the contact snapshot only."""
    graph: BodyGraph
    active: torch.Tensor      # (B,) bodies the network moves
    isolated: torch.Tensor    # (B,) free bodies with no contact candidate
    segment: torch.Tensor     # (B,) segment id (world or contact island); inactive bodies of an island
    segments: int             #      graph sit in the last, unused segment
    flags: torch.Tensor       # (B, 2) near ground, static


@dataclass
class Proposal:
    dq: torch.Tensor          # (B, 4, 3) full update; carries the autograd graph in training
    update: torch.Tensor      # (B, 6) network part: translation, rotation × radius
    log_scale: torch.Tensor   # (S, 2)
    gradient: torch.Tensor    # (B, 6) force, torque / radius at the current iterate
    structure: Structure


class BodyGNNSolver:
    def __init__(self, problem: AbdProblem, network: BodyGNN, *, world: torch.Tensor | None = None,
                 scale_by: str = "world", stretch_damping: float = 1.0, inertial_start: bool = True,
                 cap_scale: bool = True, stretch: str = "coupled", stretch_every: int = 0):
        assert scale_by in ("world", "island") and stretch in ("orth", "coupled")
        self.stretch = stretch              # "orth": orthogonality curvature only; "coupled": whole body block
        # coupled stretch step: iterations between Hessian evaluations; 0 = only when the contact snapshot
        # changes (every time step, at least)
        self.stretch_every = stretch_every
        self._body_hessian, self._hessian_age, self._hessian_key = None, 0, None
        self.problem = problem
        self.network = network
        self.scale_by = scale_by
        self.stretch_damping = stretch_damping
        self.inertial_start = inertial_start
        bodies = problem.bodies
        self.B = bodies.num_bodies
        dev = bodies.u.device
        self.world = torch.zeros(self.B, dtype=torch.int64, device=dev) if world is None else world.to(dev)
        self.worlds = int(self.world.max()) + 1
        self.radius = bodies.radius.to(problem.dtype)[:, None]
        self.free = ~bodies.static
        dat = problem.bridge.dat
        self.max_log_scale = math.log(0.5 * dat.gamma * dat.query_radius) if cap_scale else None
        self._key, self._structure = None, None
        self.reset()

    # ---------------------------------------------------------------- state

    def reset(self, bodies: torch.Tensor | None = None):
        """Forget the optimizer history (of all bodies, or of the bodies in the mask)."""
        dev, dtype = self.world.device, self.problem.dtype
        if bodies is None:
            self.last_gradient = torch.zeros((self.B, 6), dtype=dtype, device=dev)
            self.last_update = torch.zeros((self.B, 6), dtype=dtype, device=dev)
            self.log_scale = torch.full((self.B, 2), math.log(self.network.config.initial_scale), dtype=dtype, device=dev)
        else:
            self.last_gradient[bodies] = 0
            self.last_update[bodies] = 0
            self.log_scale[bodies] = math.log(self.network.config.initial_scale)

    # ---------------------------------------------------------------- structure

    def contact_pairs(self, snapshot) -> torch.Tensor:
        """Unique body pairs (K, 2), a < b, that share a detected contact candidate."""
        b, br, c = self.problem.bodies, self.problem.bridge, snapshot.contacts
        a = torch.cat([b.vertex_body[c.vertex_ids.long()], br.edge_body[c.edge_a.long()]])
        d = torch.cat([b.face_body[c.face_ids.long()], br.edge_body[c.edge_b.long()]])
        if not len(a):
            return torch.zeros((0, 2), dtype=torch.int64, device=a.device)
        key = torch.unique(torch.minimum(a, d) * self.B + torch.maximum(a, d))
        return torch.stack([key // self.B, key % self.B], 1)

    def coupled_pairs(self, pairs: torch.Tensor):
        """Contact pairs joined with the pairs of active constraints, joints and gears.

        → (pairs (K, 2) unique, a < b; in contact (K,) bool; relative constraint stiffness (K,), 0 without a
        constraint; the same for each body's world anchors (B,); relative joint stiffness (K, 2), linear and
        angular; the same for each body's joints to the world (B, 2)). Relative stiffness is
        log10(1 + k h² / m) / 3 with m the reduced mass of the pair (angular: k h² / J, J = m r² reduced):
        about 0 for a soft spring, 0.6 and up for glue and hard joints. A joint's linear stiffness is that of
        its position limits plus its stiffest axis spring; angular likewise, plus its motor; a gear's is angular.
        Constrained bodies are coupled to something, so they are never "isolated" (see the module text)."""
        p = self.problem
        h, mass, dev = p.params.dt, p.mass, pairs.device
        inertia = mass * self.radius[:, 0] ** 2
        rows = []                                           # (body a, body b, column, stiffness, inertia-like)
        cs, js, gs = p.constraints, getattr(p, "joints", None), getattr(p, "gears", None)
        if cs is not None:
            rows.append((cs.body_a, cs.body_b, 0, cs.stiffness * cs.active, mass))
        if js is not None:
            on = js.active.to(mass.dtype)
            rows.append((js.body_a, js.body_b, 1, on * (js.lin_stiffness + js.spring_stiffness[:, :3].amax(1)), mass))
            rows.append((js.body_a, js.body_b, 2,
                         on * (js.ang_stiffness + js.motor_stiffness + js.spring_stiffness[:, 3:].amax(1)), inertia))
        if gs is not None:
            rows.append((gs.body_a, gs.body_b, 2, gs.stiffness * gs.active, inertia))
        keys = [pairs[:, 0] * self.B + pairs[:, 1]]
        for a, b, _, k, _ in rows:
            two = (k > 0) & (b >= 0) & (a != b)
            keys.append(torch.minimum(a[two], b[two]) * self.B + torch.maximum(a[two], b[two]))
        unique, inverse = torch.unique(torch.cat(keys), return_inverse=True)
        in_contact = torch.zeros(len(unique), dtype=torch.bool, device=dev)
        in_contact[inverse[:len(pairs)]] = True
        ratio = torch.zeros((len(unique), 3), dtype=mass.dtype, device=dev)
        anchor = torch.zeros((self.B, 3), dtype=mass.dtype, device=dev)
        start = len(pairs)
        for (a, b, column, k, m), key in zip(rows, keys[1:]):
            two = (k > 0) & (b >= 0) & (a != b)
            reduced = 1.0 / (1.0 / m[a[two]] + 1.0 / m[b[two]])
            ratio[:, column].index_add_(0, inverse[start:start + len(key)], k[two] * h * h / reduced)
            start += len(key)
            one = (k > 0) & (b < 0)
            anchor[:, column].index_add_(0, a[one], k[one] * h * h / m[a[one]])
        scale = lambda x: torch.log10(1.0 + x) / 3.0  # noqa: E731
        ratio, anchor = scale(ratio), scale(anchor)
        return (torch.stack([unique // self.B, unique % self.B], 1), in_contact, ratio[:, 0], anchor[:, 0],
                ratio[:, 1:], anchor[:, 1:])

    @torch.no_grad()
    def structure(self, q: torch.Tensor) -> Structure:
        snapshot = self.problem.snapshot
        if self._key is snapshot:
            return self._structure
        bodies, params = self.problem.bodies, self.problem.bridge.params
        pairs = self.contact_pairs(snapshot)
        in_contact = torch.ones(len(pairs), dtype=torch.bool, device=q.device)
        relative, anchored = None, torch.zeros(self.B, dtype=q.dtype, device=q.device)
        joined, joint_anchor = None, torch.zeros((self.B, 2), dtype=q.dtype, device=q.device)
        if self.problem.extra:
            pairs, in_contact, relative, anchored, joined, joint_anchor = self.coupled_pairs(pairs)
        touched = torch.zeros(self.B, dtype=torch.bool, device=q.device)
        touched[pairs.reshape(-1)] = True
        touched |= (anchored > 0) | (joint_anchor > 0).any(1)
        near_ground = torch.zeros_like(touched)
        if params.ground_y is not None:
            low = torch.full((self.B,), float("inf"), device=q.device)
            low.scatter_reduce_(0, bodies.vertex_body, snapshot.reference[:, UP], reduce="amin", include_self=True)
            near_ground = low - params.ground_y < params.query_radius
        active = self.free & (touched | near_ground)
        isolated = self.free & ~active
        if self.scale_by == "world":
            segment, segments = self.world, self.worlds
        else:
            segment, segments = self._islands(pairs, active)
        config = self.network.config
        if config.constraints:
            relative = torch.zeros(len(pairs), dtype=q.dtype, device=q.device) if relative is None else relative
            if config.joints and joined is None:
                joined = torch.zeros((len(pairs), 2), dtype=q.dtype, device=q.device)
            graph = build_graph(pairs, q[:, 0], edge_features=config.edge_features, contact=in_contact,
                                constraint=relative, joint=joined if config.joints else None)
            flags = torch.stack([near_ground.to(q.dtype), bodies.static.to(q.dtype), anchored], 1)
            if config.joints:
                flags = torch.cat([flags, joint_anchor], 1)
        else:
            graph = build_graph(pairs, q[:, 0], edge_features=config.edge_features)
            flags = torch.stack([near_ground, bodies.static], 1)
        self._key, self._structure = snapshot, Structure(graph, active, isolated, segment, segments, flags)
        return self._structure

    def _islands(self, pairs: torch.Tensor, active: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Connected components of the contact graph over the active bodies."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        act = active.cpu().numpy()
        p = pairs.cpu().numpy()
        p = p[act[p[:, 0]] & act[p[:, 1]]] if len(p) else p
        adjacency = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(self.B, self.B))
        _, label = connected_components(adjacency, directed=False)
        ids, label_active = np.unique(label[act], return_inverse=True)
        out = np.full(self.B, len(ids), dtype=np.int64)
        out[act] = label_active
        return torch.as_tensor(out, device=active.device), len(ids) + 1

    # ---------------------------------------------------------------- one iteration

    def free_body_step(self, q: torch.Tensor, g: torch.Tensor, bodies: torch.Tensor) -> torch.Tensor:
        """Exact Newton step of inertia + gravity + orthogonality for the selected bodies (K, 4, 3)."""
        p = self.problem
        idx = bodies.nonzero()[:, 0]
        h = EI.inertia_hessian(p.m4[idx], p.params.dt) + EO.project_psd(EO.orth_hessian(q[idx], p.kv[idx]))
        return -torch.linalg.solve(h, g[idx].reshape(-1, 12, 1)).reshape(-1, 4, 3)

    @torch.no_grad()
    def body_hessian(self, q: torch.Tensor) -> torch.Tensor:
        """Per-body Hessian blocks (B, 12, 12) for the stretch step, re-evaluated every stretch_every calls."""
        stale = self._hessian_key is not self.problem.snapshot or 0 < self.stretch_every <= self._hessian_age
        if self._body_hessian is None or stale:
            self._body_hessian, self._hessian_age = self.problem.diagonal_blocks(q), 0
            self._hessian_key = self.problem.snapshot
        self._hessian_age += 1
        return self._body_hessian

    def propose(self, q: torch.Tensor, g: torch.Tensor) -> Proposal:
        """Network forward and the assembled update. Differentiable w.r.t. the weights when grad is enabled."""
        st = self.structure(q)
        force, torque, stretch = split_gradient(q, g)
        g6 = torch.cat([force, torque / self.radius], 1)
        weight = st.active.to(q.dtype)[:, None]
        count = torch.zeros(st.segments, dtype=q.dtype, device=q.device).index_add_(0, st.segment, weight[:, 0])
        pooled = torch.zeros((st.segments, 2), dtype=q.dtype, device=q.device).index_add_(0, st.segment, self.log_scale * weight)
        pooled = torch.where(count[:, None] > 0, pooled / count.clamp_min(1)[:, None],
                             torch.full_like(pooled, math.log(self.network.config.initial_scale)))
        history = BodyHistory(self.last_gradient, self.last_update, pooled)
        features = self.network.features(g6, history, st.active, st.segment, st.flags)
        update, log_scale = self.network(features, st.graph, st.active, st.segment, pooled)
        if self.stretch == "coupled":
            s = stretch_step_coupled(q, stretch, self.body_hessian(q))
        else:
            s = stretch_step(stretch, self.problem.kv)
        s = s * (self.stretch_damping * weight[:, :, None])
        dq = rigid_update(q, update[:, :3], update[:, 3:] / self.radius, s) * weight[:, :, None]
        if st.isolated.any():
            dq = dq.index_add(0, st.isolated.nonzero()[:, 0], self.free_body_step(q, g, st.isolated))
        return Proposal(dq, update, log_scale, g6, st)

    @torch.no_grad()
    def accept(self, proposal: Proposal, alpha: torch.Tensor):
        """Store the history of an applied update (alpha: per-body truncation fraction)."""
        st = proposal.structure
        log_scale = proposal.log_scale.detach()
        if self.max_log_scale is not None:
            log_scale = log_scale.clamp_max(self.max_log_scale)
        self.last_gradient = proposal.gradient.detach().clone()
        self.last_update = alpha[:, None] * proposal.update.detach()
        self.log_scale = torch.where(st.active[:, None], log_scale[st.segment], self.log_scale)

    @torch.no_grad()
    def start_step(self, q: torch.Tensor) -> torch.Tensor:
        """Truncated move of the bodies in contact to the inertial target (call after `problem.begin_step`)."""
        self._body_hessian = None
        if not self.inertial_start:
            return q
        st = self.structure(q)
        dq = (self.problem.q_tilde - q) * st.active.to(q.dtype)[:, None, None]
        q_new, _ = self.problem.apply(q, dq)
        return q_new

    # ---------------------------------------------------------------- one time step (inference)

    @torch.no_grad()
    def solve_step(self, problem: AbdProblem, q, *, max_iters=20, rel_tol=0.0, abs_tol=0.0, keep_best=False):
        """`keep_best`: return the iterate with the lowest residual instead of the last one (the optimizer
        history still follows the last one)."""
        assert problem is self.problem
        log = SolveLog()
        log.status = "fixed_iters"
        t0 = now()
        q = self.start_step(q)
        g = problem.gradient(q)
        log.record(problem.residual(g), t0)
        best, best_residual = q, log.residual[0]
        target = max(rel_tol * max(log.residual[0], problem.force_scale), abs_tol)
        for _ in range(max_iters):
            if log.residual[-1] <= target:
                log.status = "converged"
                break
            proposal = self.propose(q, g)
            q, alpha = problem.apply(q, proposal.dq)
            self.accept(proposal, alpha)
            g = problem.gradient(q)
            log.record(problem.residual(g), t0, alpha)
            if not math.isfinite(log.residual[-1]):
                log.status = "nan"
                break
            if log.residual[-1] < best_residual:
                best, best_residual = q, log.residual[-1]
        if keep_best and best is not q:
            log.record(best_residual, t0)
            return best, log
        return q, log
