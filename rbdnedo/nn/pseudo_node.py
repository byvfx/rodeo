"""Zero-shot test of the pretrained NeDO optimizer on affine bodies (HANDOFF §7 Phase 1.6).

Each body becomes 4 graph nodes. NeDO's network takes a 3-vector gradient per node and returns a
3-vector update per node, so the body's 12 DOF are presented as four 3-vectors:

  mode="raw":     nodes = (p, a1, a2, a3); gradient rows = ∂E/∂q rows; update rows = Δq rows.
                  Rows have mixed units (N vs N·m, m vs 1), which the network has never seen.
  mode="points":  nodes = four material points X0 = p, Xk = p + L a_k (the body frame's origin and axis
                  tips, L = a body length). Then gradients are forces [N] on points and updates are
                  displacements [m], exactly as for cloth vertices (length="rms": L = body size;
                  length="balanced": L chosen so rigidity and inertia are equally stiff per point):
                      ∂E/∂X0 = g_p − Σ_k g_ak / L,   ∂E/∂Xk = g_ak / L
                      Δp = ΔX0,                      Δa_k = (ΔXk − ΔX0) / L

Graph: K4 clique per body + self loops (+ all 16 node pairs between bodies that share a detected
contact pair). No per-vertex truncation: the proposed Δq goes through the body-level DAT, like every
other solver here. There is no line search and no energy evaluation (as in NeDO).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_NEDO = Path(__file__).resolve().parents[2] / "third_party" / "nedo"
if str(_NEDO) not in sys.path:
    sys.path.insert(0, str(_NEDO))

from nedo.config import inference_weights, load_checkpoint  # noqa: E402
from nedo.nn.network import LearnedOptimizer, MeshGraph  # noqa: E402
from nedo.state import History  # noqa: E402

from ..solvers.common import SolveLog, now  # noqa: E402
from ..solvers.problem import AbdProblem  # noqa: E402


def load_network(path, device="cuda") -> LearnedOptimizer:
    weights = inference_weights(load_checkpoint(Path(path)))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    return network


class PseudoNodeSolver:
    def __init__(self, problem: AbdProblem, network: LearnedOptimizer, *, mode: str = "points",
                 contact_edges: bool = True, length: str = "rms", length_scale: float = 1.0,
                 cap_scale: bool = True):
        assert mode in ("raw", "points")
        self.problem = problem
        self.network = network
        self.mode = mode
        self.contact_edges = contact_edges
        bodies = problem.bodies
        self.B = bodies.num_bodies
        dev = bodies.u.device
        # L: RMS vertex distance from the COM, so the frame points sit at the body's own size.
        rms = torch.zeros(self.B, dtype=torch.float64, device=dev)
        rms.index_add_(0, bodies.vertex_body, (bodies.xbar.double() ** 2).sum(1))
        count = torch.bincount(bodies.vertex_body, minlength=self.B).clamp_min(1)
        if length == "balanced":
            # Frame points placed where the rigidity stiffness seen by a point, 8κV/L², equals its
            # inertial stiffness m/h²: L = h·sqrt(8κV/m). Removes the κ-conditioning from node space.
            h = problem.params.dt
            base = h * (8.0 * problem.kv / problem.mass.clamp_min(1e-30)).sqrt()
        else:
            base = (rms / count).sqrt()
        self.L = (length_scale * base)[:, None, None]
        self.pinned = bodies.static.repeat_interleave(4)
        dat = problem.bridge.dat
        self.max_log_scale = math.log(0.5 * dat.gamma * dat.query_radius) if cap_scale else None
        ids = torch.arange(4 * self.B, device=dev).reshape(self.B, 4)
        clique = torch.stack([ids[:, :, None].expand(-1, 4, 4).reshape(-1),
                              ids[:, None, :].expand(-1, 4, 4).reshape(-1)])     # includes self loops
        self._node_ids, self._clique = ids, clique
        self._graph_key, self._graph = None, None
        self.history = None

    def reset(self):
        self.history = None

    # ---------------------------------------------------------------- q ↔ nodes

    def node_gradient(self, g):
        if self.mode == "raw":
            return g
        out = g / self.L
        out[:, 0] = g[:, 0] - out[:, 1:].sum(1)
        return out

    def node_update_to_dq(self, dx):
        if self.mode == "raw":
            return dx
        dq = (dx - dx[:, :1]) / self.L
        dq[:, 0] = dx[:, 0]
        return dq

    def dq_to_node_update(self, dq):
        if self.mode == "raw":
            return dq
        dx = dq * self.L + dq[:, :1]
        dx[:, 0] = dq[:, 0]
        return dx

    # ---------------------------------------------------------------- graph

    def graph(self) -> MeshGraph:
        snap = self.problem.snapshot
        if self._graph_key is snap:
            return self._graph
        edges = self._clique
        if self.contact_edges:
            b, br, c = self.problem.bodies, self.problem.bridge, snap.contacts
            a = torch.cat([b.vertex_body[c.vertex_ids.long()], br.edge_body[c.edge_a.long()]])
            d = torch.cat([b.face_body[c.face_ids.long()], br.edge_body[c.edge_b.long()]])
            if len(a):
                key = torch.unique(torch.minimum(a, d) * self.B + torch.maximum(a, d))
                a, d = key // self.B, key % self.B
                src = self._node_ids[a][:, :, None].expand(-1, 4, 4).reshape(-1)
                dst = self._node_ids[d][:, None, :].expand(-1, 4, 4).reshape(-1)
                edges = torch.cat([edges, torch.stack([src, dst]), torch.stack([dst, src])], 1)
        self._graph_key, self._graph = snap, MeshGraph.build(edges, 4 * self.B)
        return self._graph

    # ---------------------------------------------------------------- one time step

    @torch.no_grad()
    def solve_step(self, problem: AbdProblem, q, *, max_iters=30, rel_tol=0.0, abs_tol=0.0):
        assert problem is self.problem
        log = SolveLog()
        log.status = "fixed_iters"
        t0 = now()
        g = problem.gradient(q)
        log.record(problem.residual(g), t0)
        target = max(rel_tol * max(log.residual[0], problem.force_scale), abs_tol)
        if self.history is None:
            self.history = self.network.initial_history(torch.zeros((1, 4 * self.B, 3), device=q.device))
        for _ in range(max_iters):
            if log.residual[-1] <= target:
                log.status = "converged"
                break
            gx = self.node_gradient(g).reshape(1, -1, 3).float()
            update, history = self.network(gradient=gx, history=self.history, pinned=self.pinned, graph=self.graph())
            dq = self.node_update_to_dq(update[0].reshape(self.B, 4, 3).to(q.dtype))
            q_new, alpha = problem.apply(q, dq)
            actual = self.dq_to_node_update(q_new - q).reshape(1, -1, 3).float()
            log_scale = history.log_scale if self.max_log_scale is None else history.log_scale.clamp_max(self.max_log_scale)
            self.history = History(history.last_gradient, actual, log_scale)
            q = q_new
            g = problem.gradient(q)
            log.record(problem.residual(g), t0, alpha)
            if not math.isfinite(log.residual[-1]):
                log.status = "nan"
                break
        return q, log
