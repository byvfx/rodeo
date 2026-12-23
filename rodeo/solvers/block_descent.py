"""Block descent over bodies (VBD-style): per-body 12×12 solves with graph colouring.

One iteration = one gradient + one block-Hessian evaluation, then a coloured block Gauss–Seidel sweep
on the local quadratic model:  d_b = −H_bb⁻¹ (g_b + Σ_{a≠b} H_ba d_a), bodies of one colour solved as a
batch (they share no contact, so their blocks decouple). The summed step then goes through the same
body-level truncation and merit check as Newton.

Difference from full AVBD (Giles et al. 2025): no augmented-Lagrangian dual update / stiffness
ramping. AL would change the objective (hard constraints instead of NeDO's penalty), and the Phase 1
comparison needs every solver to minimize the *same* incremental potential. See EXPERIMENTS.md.
"""
from __future__ import annotations

import torch

from .common import SolveLog, coupled_groups, globalized_update, inertial_start, now
from .problem import AbdProblem


def greedy_coloring(num_bodies: int, off_index: torch.Tensor) -> list[torch.Tensor]:
    """Colour the contact graph so that no two bodies in contact share a colour."""
    device = off_index.device
    if len(off_index) == 0:
        return [torch.arange(num_bodies, device=device)]
    edges = off_index.cpu().tolist()
    adj = [[] for _ in range(num_bodies)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    color = [-1] * num_bodies
    for v in sorted(range(num_bodies), key=lambda i: -len(adj[i])):
        used = {color[n] for n in adj[v]}
        c = 0
        while c in used:
            c += 1
        color[v] = c
    ct = torch.tensor(color, device=device)
    return [torch.nonzero(ct == c).flatten() for c in range(int(ct.max()) + 1)]


@torch.no_grad()
def block_direction(problem: AbdProblem, q, g, *, sweeps: int = 1, secant_friction=False):
    diag, off_i, off_b = problem.hessian_blocks(q, secant_friction=secant_friction)
    b = diag.shape[0]
    gf = g.reshape(b, 12)
    d = torch.zeros_like(gf)
    colors = greedy_coloring(b, off_i)
    lu = torch.linalg.lu_factor(diag)
    for _ in range(sweeps):
        for idx in colors:
            rhs = -(gf[idx] + off_diagonal_product(off_i, off_b, d)[idx])
            d[idx] = torch.linalg.lu_solve(lu[0][idx], lu[1][idx], rhs[:, :, None])[:, :, 0]
    return d.reshape(g.shape), len(colors)


def off_diagonal_product(off_index, off_blocks, x):
    """Σ over coupled pairs of H_ab x_b (and H_abᵀ x_a), per body. x is (B,12)."""
    y = torch.zeros_like(x)
    if len(off_index):
        a, c = off_index[:, 0], off_index[:, 1]
        y.index_add_(0, a, torch.einsum("kij,kj->ki", off_blocks, x[c]))
        y.index_add_(0, c, torch.einsum("kji,kj->ki", off_blocks, x[a]))
    return y


class ClusterCorrection:
    """Coarse part of the preconditioner: every glued cluster moves as one affine body.

    A sweep (or a per-body preconditioner) passes information one body per pass, so the motion of a glued
    cluster as a whole converges last. That motion is x → x + δp + δA x applied to all its bodies, i.e.
    δq_b = W_b c with W_b = [e₀ | q_b] (4×4, acting on the rows of q_b) and c the cluster's 12 unknowns.
    This solves the Newton system restricted to those unknowns exactly: Pᵀ H P y = Pᵀ r, z = P y.
    Clusters are the connected components (two bodies or more) of `pairs`.
    """

    def __init__(self, q, diag, off_index, off_blocks, pairs):
        b = q.shape[0]
        label = coupled_groups(b, pairs)
        sizes = torch.bincount(label, minlength=b)
        keep = torch.nonzero(sizes > 1).flatten()
        self.count = len(keep)
        if self.count == 0:
            return
        remap = torch.full((b,), -1, dtype=torch.long, device=q.device)
        remap[keep] = torch.arange(self.count, device=q.device)
        cluster = remap[label]                                   # (B,) cluster of each body, −1 = on its own
        self.members = torch.nonzero(cluster >= 0).flatten()
        self.cluster = cluster[self.members]
        w = torch.zeros((len(self.members), 4, 4), dtype=q.dtype, device=q.device)
        w[:, 0, 0] = 1.0
        w[:, :, 1:] = q[self.members]
        self.basis = torch.kron(w, torch.eye(3, dtype=q.dtype, device=q.device))   # (M,12,12) = P per body
        local = torch.full((b,), -1, dtype=torch.long, device=q.device)
        local[self.members] = torch.arange(len(self.members), device=q.device)
        n = self.count
        coarse = torch.zeros((n * n, 12, 12), dtype=q.dtype, device=q.device)
        coarse.index_add_(0, self.cluster * (n + 1),
                          torch.einsum("mji,mjk,mkl->mil", self.basis, diag[self.members], self.basis))
        if len(off_index):
            la, lc = local[off_index[:, 0]], local[off_index[:, 1]]
            both = (la >= 0) & (lc >= 0)
            la, lc = la[both], lc[both]
            blk = torch.einsum("kji,kjl,klm->kim", self.basis[la], off_blocks[both], self.basis[lc])
            coarse.index_add_(0, self.cluster[la] * n + self.cluster[lc], blk)
            coarse.index_add_(0, self.cluster[lc] * n + self.cluster[la], blk.transpose(1, 2))
        coarse = coarse.reshape(n, n, 12, 12).permute(0, 2, 1, 3).reshape(12 * n, 12 * n)
        shift = 1e-9 * coarse.diagonal().abs().mean() * torch.eye(12 * n, dtype=q.dtype, device=q.device)
        self.chol = torch.linalg.cholesky(coarse + shift)

    def __call__(self, r):
        z = torch.zeros_like(r)
        if self.count == 0:
            return z
        rc = torch.zeros((self.count, 12), dtype=r.dtype, device=r.device)
        rc.index_add_(0, self.cluster, torch.einsum("mji,mj->mi", self.basis, r[self.members]))
        y = torch.cholesky_solve(rc.reshape(-1, 1), self.chol).reshape(self.count, 12)
        z[self.members] = torch.einsum("mij,mj->mi", self.basis, y[self.cluster])
        return z


@torch.no_grad()
def cg_solve(diag, off_index, off_blocks, rhs, *, iters=30, tol=1e-2, coarse=None):
    """Conjugate gradients on the block system H x = rhs, preconditioned by the per-body blocks plus,
    with `coarse`, the cluster correction. Stops at ‖r‖ ≤ tol·‖rhs‖ or after `iters`. Returns (x, iterations).
    Any iterate is a descent direction for rhs = −g (H and the preconditioner are positive definite)."""
    lu = torch.linalg.lu_factor(diag)

    def product(x):
        return torch.einsum("bij,bj->bi", diag, x) + off_diagonal_product(off_index, off_blocks, x)

    def blocks(r):
        return torch.linalg.lu_solve(lu[0], lu[1], r[:, :, None])[:, :, 0]

    def precondition(r):
        # Clusters first, the per-body blocks on what is left, clusters again: C r + (I − C H) D⁻¹ (I − H C) r.
        # Symmetric and positive definite (C H C = C). Adding the two parts instead leaves the per-body part
        # to undo a cluster motion the coarse solve already had right, and gains little.
        if coarse is None or coarse.count == 0:
            return blocks(r)
        z = coarse(r)
        t = blocks(r - product(z))
        return z + t - coarse(product(t))

    x = torch.zeros_like(rhs)
    target = tol * float(rhs.norm())
    if target == 0.0:
        return x, 0
    r = rhs.clone()
    z = precondition(r)
    p = z.clone()
    rz = (r * z).sum()
    done = 0
    for done in range(1, iters + 1):
        hp = product(p)
        step = rz / (p * hp).sum()
        x += step * p
        r -= step * hp
        if float(r.norm()) <= target:
            break
        z = precondition(r)
        rz_new = (r * z).sum()
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, done


def glued_pairs(problem: AbdProblem, device) -> torch.Tensor:
    """(K,2) body pairs joined by an active constraint, joint or gear (the clusters of `ClusterCorrection`)."""
    out = [torch.empty((0, 2), dtype=torch.long, device=device)]
    for cs in getattr(problem, "extra", None) or [getattr(problem, "constraints", None)]:
        if cs is not None and getattr(cs, "active", None) is not None:      # a weld has none until it welds
            on = cs.active & (cs.body_b >= 0) & (cs.body_a != cs.body_b)
            out.append(torch.stack([cs.body_a[on], cs.body_b[on]], dim=1))
    return torch.cat(out)


@torch.no_grad()
def cg_direction(problem: AbdProblem, q, g, *, iters=30, tol=1e-2, clusters=True, secant_friction=False):
    """Inexact Newton direction: the same block system as the sweep, solved by `cg_solve`."""
    diag, off_i, off_b = problem.hessian_blocks(q, secant_friction=secant_friction)
    coarse = ClusterCorrection(q, diag, off_i, off_b, glued_pairs(problem, q.device)) if clusters else None
    d, done = cg_solve(diag, off_i, off_b, -g.reshape(-1, 12), iters=iters, tol=tol, coarse=coarse)
    return d.reshape(g.shape), done


@torch.no_grad()
def solve_step(problem: AbdProblem, q, *, max_iters=50, rel_tol=1e-6, abs_tol=0.0, sweeps=1,
               line_search=True, inner="sweep", cg_iters=30, cg_tol=1e-2, clusters=True,
               start_passes=0, secant_friction=False, strict=True, retries=1) -> tuple:
    """inner = "sweep": one coloured Gauss–Seidel pass per iteration (Phases 1–2).
    inner = "cg": preconditioned conjugate gradients with the cluster correction, for glued bodies, where
    the sweep needs hundreds of passes (EXPERIMENTS.md, Phase 3).
    `secant_friction`, `strict`: see `newton.solve_step`.
    `retries` (inner "cg"): a direction solved only to `cg_tol` can lower the energy and raise the residual, and the step
    then stalls in a worse state than it started; accepted, that state snapped 82 glue bonds of the tube at once
    (EXPERIMENTS.md, 2026-12-20). A step that stalls is solved again from its start, the inner solve 100 times tighter,
    up to this many times. Steps that converge cost nothing more."""
    log = SolveLog()
    t0 = now()
    q_start = q
    g = problem.gradient(q)
    log.record(problem.residual(g), t0)
    target = max(rel_tol * max(log.residual[0], problem.force_scale), abs_tol)
    if start_passes:          # see `newton.solve_step`
        q, used = inertial_start(problem, q, passes=start_passes)
        if used:
            g = problem.gradient(q)
            log.record(problem.residual(g), t0)
    for attempt in range(1 + (retries if inner == "cg" else 0)):
        if attempt:
            cg_tol, cg_iters = cg_tol * 1e-2, cg_iters * 4
            q = q_start
            problem.refresh(q)
            g = problem.gradient(q)
            log.record(problem.residual(g), t0)
            log.retries += 1
        log.status = "max_iters"
        secant = bool(secant_friction)
        for _ in range(max_iters):
            if log.residual[-1] <= target:
                log.status = "converged"
                break
            if inner == "cg":
                d, _ = cg_direction(problem, q, g, iters=cg_iters, tol=cg_tol, clusters=clusters, secant_friction=secant)
            else:
                d, _ = block_direction(problem, q, g, sweeps=sweeps, secant_friction=secant)
            q, g, alpha, s, ok = globalized_update(problem, q, g, d, line_search=line_search,
                                                   groups=coupled_groups(q.shape[0], problem.coupling), strict=strict)
            log.record(problem.residual(g), t0, alpha, s)
            if not ok or float(alpha.max()) == 0.0:
                log.status = "stalled" if not ok else "truncated"
                break
            if secant_friction == "auto" and log.residual[-1] > 0.5 * log.residual[-2]:
                secant = not secant
        if log.residual[-1] <= target:
            log.status = "converged"        # on the last iteration allowed, or just before nothing moved any more
        if log.status not in ("stalled", "truncated"):
            break
    return q, log
