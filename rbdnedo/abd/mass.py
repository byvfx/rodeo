"""ABD body state layout, Jacobian and mass matrix.

Layout: q_b is stored as a (4, 3) block of rows [p, a1, a2, a3], where a_k is column k of A. Flattened
row-major this is the 12-vector (p, a1, a2, a3) from HANDOFF §3.1. With u_i = (1, x̄_i) ∈ R⁴:

    x_i = p + A x̄_i = Σ_k u_ik q_b[k]          (J_i = u_iᵀ ⊗ I₃, a 3×12 matrix)
    M_b = Σ_i m_i J_iᵀ J_i = M4_b ⊗ I₃,          M4_b = ρ [[V, 0], [0, S]]   (first moment 0 at COM)

so every q-space quadratic form only needs the 4×4 matrix M4 and a contraction over the row index.
For the Gauss–Newton contact blocks: J_aᵀ H J_b = (u_a u_bᵀ) ⊗ H.
"""
from __future__ import annotations

import numpy as np
import torch

from .rest_moments import RestMoments


def mass4(moments: RestMoments, density: float) -> np.ndarray:
    m4 = np.zeros((4, 4))
    m4[0, 0] = density * moments.volume
    m4[1:, 1:] = density * moments.second_moment
    return m4


def mass12(m4: np.ndarray | torch.Tensor):
    """Dense 12×12 (or batched) mass matrix, M4 ⊗ I₃, in the flattened (p, a1, a2, a3) order."""
    if isinstance(m4, np.ndarray):
        return np.kron(m4, np.eye(3))
    eye = torch.eye(3, dtype=m4.dtype, device=m4.device)
    return torch.einsum("...kl,cd->...kcld", m4, eye).reshape(*m4.shape[:-2], 12, 12)


def jacobian(xbar: np.ndarray) -> np.ndarray:
    """(n, 3, 12) per-vertex Jacobians J_i = [I, x̄_x I, x̄_y I, x̄_z I]."""
    u = np.concatenate([np.ones((len(xbar), 1)), xbar], axis=1)
    return np.einsum("nk,cd->nckd", u, np.eye(3)).reshape(len(xbar), 3, 12)


def identity_q(p: np.ndarray) -> np.ndarray:
    """(B, 4, 3) states with A = I at translations p."""
    q = np.zeros((len(p), 4, 3))
    q[:, 0] = p
    q[:, 1:] = np.eye(3)
    return q


def affine_of(q: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) affine matrices A with A[:, :, k] = a_k."""
    return q[..., 1:, :].transpose(-1, -2)
