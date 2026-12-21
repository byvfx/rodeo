"""Orthogonality (rigidity) potential of ABD (Lan et al. 2022):  V = κ · V_b · ‖AᵀA − I‖²_F.

With a_k the rows q_b[1:] (columns of A), C = AᵀA − I has C_jk = a_j·a_k − δ_jk and

    ∂V/∂a_k        = 4 κ V_b Σ_j C_jk a_j
    ∂²V/∂a_k∂a_i   = 4 κ V_b [ C_ik I + a_i a_kᵀ + δ_ik A Aᵀ ]     (A Aᵀ = Σ_j a_j a_jᵀ)

The Hessian is indefinite away from the rigid manifold; `project_psd` clamps eigenvalues.
"""
from __future__ import annotations

import torch


def _rows(q):
    return q[:, 1:, :]  # (B, 3, 3): row k = a_k


def orth_value(q, kappa_volume):
    a = _rows(q)
    c = a @ a.transpose(1, 2) - torch.eye(3, dtype=q.dtype, device=q.device)
    return (kappa_volume * (c * c).sum((1, 2))).sum()


def orth_residual(q):
    """Per body ‖AᵀA − I‖_F (the rigidity-drift metric of HANDOFF §5)."""
    a = _rows(q)
    c = a @ a.transpose(1, 2) - torch.eye(3, dtype=q.dtype, device=q.device)
    return torch.linalg.matrix_norm(c)


def orth_gradient(q, kappa_volume):
    a = _rows(q)
    c = a @ a.transpose(1, 2) - torch.eye(3, dtype=q.dtype, device=q.device)
    out = torch.zeros_like(q)
    out[:, 1:, :] = 4.0 * kappa_volume[:, None, None] * (c @ a)  # row k: Σ_j C_kj a_j (C symmetric)
    return out


def orth_hessian(q, kappa_volume):
    """(B, 12, 12) Hessian (zero on the p block)."""
    a = _rows(q)
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    c = a @ a.transpose(1, 2) - eye
    aat = a.transpose(1, 2) @ a                        # [c, d] = Σ_j a_j[c] a_j[d]
    s = 4.0 * kappa_volume[:, None, None]
    h = torch.zeros(q.shape[0], 4, 3, 4, 3, dtype=q.dtype, device=q.device)
    for k in range(3):
        for i in range(3):
            # ∂g_k[c]/∂a_i[d] = C_ik δ_cd + a_i[c] a_k[d] + δ_ik (AAᵀ)[c, d]
            blk = c[:, i, k, None, None] * eye + a[:, i, :, None] * a[:, k, None, :]
            if i == k:
                blk = blk + aat
            h[:, k + 1, :, i + 1, :] = s * blk
    return h.reshape(-1, 12, 12)


def project_psd(h: torch.Tensor, floor: float = 0.0) -> torch.Tensor:
    """Clamp eigenvalues of symmetric (…, n, n) blocks to ≥ floor."""
    h = 0.5 * (h + h.transpose(-1, -2))
    try:
        w, v = torch.linalg.eigh(h)
    except torch.linalg.LinAlgError:
        # cuSOLVER's batched solver can fail to converge on blocks with repeated eigenvalues (a nearly rigid body's
        # orthogonality Hessian): one 1000-piece run stopped so in frame 38 of 48, and its rerun did not (2026-12-21).
        w, v = (t.to(h.device) for t in torch.linalg.eigh(h.cpu()))
    return (v * w.clamp_min(floor)[..., None, :]) @ v.transpose(-1, -2)
