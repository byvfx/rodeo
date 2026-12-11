"""Inertia and gravity in q-space, in NeDO's scaling (incremental potential divided by h²).

    E_inertia(q) = 1/(2h²) Σ_b Σ_kl M4_b[k,l] (q_b[k] − q̃_b[k]) · (q_b[l] − q̃_b[l])
    E_gravity(q) = g Σ_b m_b p_b,y              (COM at the origin of x̄, so ∫ρ g·x = g m p_y)
"""
from __future__ import annotations

import torch

UP = 1  # y-up, like NeDO and Houdini


def inertia_value(q, q_tilde, m4, h):
    d = q - q_tilde
    return 0.5 / (h * h) * (d * (m4 @ d)).sum()


def inertia_gradient(q, q_tilde, m4, h):
    return (m4 @ (q - q_tilde)) / (h * h)


def inertia_hessian(m4, h):
    """(B, 12, 12) = M4 ⊗ I₃ / h²."""
    eye = torch.eye(3, dtype=m4.dtype, device=m4.device)
    return torch.einsum("bkl,cd->bkcld", m4, eye).reshape(-1, 12, 12) / (h * h)


def gravity_value(q, mass, g):
    return g * (mass * q[:, 0, UP]).sum()


def gravity_gradient(q, mass, g):
    out = torch.zeros_like(q)
    out[:, 0, UP] = g * mass
    return out
