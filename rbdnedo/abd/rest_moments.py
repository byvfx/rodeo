"""Volume moments of a closed, outward-wound triangle mesh (divergence theorem / signed tets).

For each triangle (a, b, c), the tet (o, a, b, c) with o an interior reference point contributes
    V   = det / 6,                det = a·(b×c)  (positions relative to o)
    ∫x  = V (a + b + c) / 4
    ∫xxᵀ = det / 120 · (a aᵀ + b bᵀ + c cᵀ + s sᵀ),   s = a + b + c
Signed volumes make this exact for any closed orientable mesh (convex or not).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RestMoments:
    volume: float
    centroid: np.ndarray        # (3,) centre of volume, world/rest frame
    second_moment: np.ndarray   # (3, 3) ∫ x̄ x̄ᵀ dV about the centroid (unit density)

    def inertia_tensor(self, density: float) -> np.ndarray:
        """Classical inertia tensor ρ(tr(S) I − S) about the centroid, for checks."""
        s = density * self.second_moment
        return np.trace(s) * np.eye(3) - s


def mesh_moments(vertices: np.ndarray, faces: np.ndarray) -> RestMoments:
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    origin = v.mean(0)
    a, b, c = (v[f[:, k]] - origin for k in range(3))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    volume = det.sum() / 6.0
    if volume <= 0:
        raise ValueError(f"mesh volume {volume:.3e} <= 0: not closed or wound inward")
    s = a + b + c
    first = (det[:, None] * s).sum(0) / 24.0
    outer = lambda u: u[:, :, None] * u[:, None, :]  # noqa: E731
    second = (det[:, None, None] * (outer(a) + outer(b) + outer(c) + outer(s))).sum(0) / 120.0
    centroid_rel = first / volume
    second_c = second - volume * np.outer(centroid_rel, centroid_rel)
    return RestMoments(float(volume), origin + centroid_rel, 0.5 * (second_c + second_c.T))
