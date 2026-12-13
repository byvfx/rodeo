"""Rigid / stretch coordinates of an affine body's 12 DOF, for the body network (HANDOFF §3.4 B).

The orthogonality energy (κ = 1e8 Pa) makes the 12 DOF of q_b = (p, a1, a2, a3) very unevenly stiff: a
step that changes AᵀA is punished about 1e4 times harder than one that does not. So the update is
written as  A ← (I + S) R(θ) A,  p ← p + Δp  with

    Δp   translation [m]
    θ    rotation vector [rad]; R(θ) is the exact rotation, which leaves AᵀA (and the stiff energy) unchanged
    S    symmetric 3×3 stretch, the only part the stiff energy sees

and the gradient is expressed in the matching (dual) coordinates, from δA = ([δθ]× + δS) A:

    force   = ∂E/∂p                         [N]
    torque  = Σ_k a_k × ∂E/∂a_k             [N·m]   (minus the physical torque about the COM)
    stretch = sym(Σ_k ∂E/∂a_k ⊗ a_k)        [N·m]

Rows 1..3 of q_b (and of a gradient) are the columns a_k of A, as everywhere in `rodeo.abd`.
"""
from __future__ import annotations

import torch


def rodrigues(theta: torch.Tensor) -> torch.Tensor:
    """Rotation matrices exp([θ]×), (B, 3) → (B, 3, 3). Differentiable, series near θ = 0."""
    angle2 = (theta * theta).sum(1)
    small = angle2 < 1e-8
    angle = angle2.clamp_min(1e-16).sqrt()
    a = torch.where(small, 1 - angle2 / 6, torch.sin(angle) / angle)                 # sin φ / φ
    b = torch.where(small, 0.5 - angle2 / 24, (1 - torch.cos(angle)) / angle2.clamp_min(1e-16))
    x, y, z = theta.unbind(1)
    o = torch.zeros_like(x)
    k = torch.stack([o, -z, y, z, o, -x, -y, x, o], 1).reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=theta.dtype, device=theta.device)
    return eye + a[:, None, None] * k + b[:, None, None] * (k @ k)


def split_gradient(q: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(force (B,3), torque (B,3), stretch (B,3,3) symmetric) of a q-space gradient g (B,4,3)."""
    a, ga = q[:, 1:], g[:, 1:]
    torque = torch.cross(a, ga, dim=2).sum(1)
    m = torch.einsum("bki,bkj->bij", ga, a)
    return g[:, 0], torque, 0.5 * (m + m.transpose(1, 2))


def rigid_update(q: torch.Tensor, dp: torch.Tensor, theta: torch.Tensor,
                 stretch: torch.Tensor | None = None) -> torch.Tensor:
    """Δq (B,4,3) of p ← p + Δp, A ← (I + S) R(θ) A."""
    t = rodrigues(theta)
    if stretch is not None:
        t = (torch.eye(3, dtype=q.dtype, device=q.device) + stretch) @ t
    a = q[:, 1:]
    return torch.cat([dp[:, None, :], a @ t.transpose(1, 2) - a], 1)


def stretch_step(stretch_gradient: torch.Tensor, kappa_volume: torch.Tensor) -> torch.Tensor:
    """Newton step of the stiff block alone: S = −stretch gradient / (8 κ V).

    Near a rotation, A = (I + S) R gives V_orth = κV ‖2S + S²‖² ≈ 4 κV ‖S‖²_F, so its Hessian on S is
    8 κV · I. Inertia (m r²/h²) and contact (k r²) stiffness on S are 2–4 decades smaller and are left out.
    """
    return -stretch_gradient / (8.0 * kappa_volume[:, None, None])


# symmetric basis of S: three diagonal entries, then (0,1), (0,2), (1,2) with both off-diagonal entries set
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def stretch_basis(dtype, device) -> torch.Tensor:
    """(6, 3, 3) symmetric basis matrices E_m of the stretch S = Σ c_m E_m."""
    e = torch.zeros((6, 3, 3), dtype=dtype, device=device)
    for m, (i, j) in enumerate(_PAIRS):
        e[m, i, j] = e[m, j, i] = 1.0
    return e


def stretch_step_coupled(q: torch.Tensor, stretch_gradient: torch.Tensor, body_hessian: torch.Tensor) -> torch.Tensor:
    """Newton step of the stretch block against the body's whole Hessian block (B, 12, 12).

    `stretch_step` counts the orthogonality energy only. That holds while everything else is much softer;
    with contact stiffness 1e6 on a loaded stack the contact term on S reaches 8 κV, the step overshoots and
    the iteration settles into a two-cycle (squashed body / hard contact force) that never converges. Here
    the 6×6 Hessian on S is the body block projected on the stretch directions δa_k = E_m a_k, so inertia,
    contact and constraints are all counted. With the orthogonality energy alone it reduces to `stretch_step`.
    """
    e = stretch_basis(q.dtype, q.device)
    a = q[:, 1:]                                                          # (B, k, j): row k is column a_k of A
    jac = torch.einsum("mij,bkj->bmki", e, a).reshape(len(q), 6, 9)       # δ(a_1, a_2, a_3) per unit c_m
    h = jac @ body_hessian[:, 3:, 3:] @ jac.transpose(1, 2)
    rhs = torch.einsum("mij,bij->bm", e, stretch_gradient)               # ⟨∂E/∂A, E_m A⟩ = ⟨stretch, E_m⟩
    c = -torch.linalg.solve(h, rhs[:, :, None])[:, :, 0]
    return torch.einsum("bm,mij->bij", c, e)
