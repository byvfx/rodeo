"""A set of affine bodies: surface vertices in the rest (COM) frame, mass data, and q ↔ x maps."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .mass import identity_q, mass4
from .rest_moments import mesh_moments


@dataclass
class AffineBodies:
    xbar: torch.Tensor          # (N, 3) surface vertices relative to their body's COM
    u: torch.Tensor             # (N, 4) (1, x̄)
    faces: torch.Tensor         # (F, 3) global vertex ids, outward wound
    vertex_body: torch.Tensor   # (N,) int64
    face_body: torch.Tensor     # (F,) int64
    m4: torch.Tensor            # (B, 4, 4)
    volume: torch.Tensor        # (B,)
    radius: torch.Tensor        # (B,) max |x̄| per body
    static: torch.Tensor        # (B,) bool: kinematic bodies (not optimized)

    @property
    def num_bodies(self) -> int:
        return self.m4.shape[0]

    @property
    def mass(self) -> torch.Tensor:
        return self.m4[:, 0, 0]

    @classmethod
    def from_meshes(cls, meshes, density: float | list[float], *, static=None, device="cuda",
                    dtype=torch.float32):
        """meshes: list of (vertices_world (n,3), faces (f,3)). Returns (bodies, q0 with A = I)."""
        dens = np.broadcast_to(np.asarray(density, np.float64), (len(meshes),))
        xbar, faces, vb, fb, m4, vol, rad, coms = [], [], [], [], [], [], [], []
        offset = 0
        for b, (v, f) in enumerate(meshes):
            mom = mesh_moments(v, f)
            xb = np.asarray(v, np.float64) - mom.centroid
            xbar.append(xb)
            faces.append(np.asarray(f, np.int64) + offset)
            vb.append(np.full(len(xb), b))
            fb.append(np.full(len(f), b))
            m4.append(mass4(mom, dens[b]))
            vol.append(mom.volume)
            rad.append(np.linalg.norm(xb, axis=1).max())
            coms.append(mom.centroid)
            offset += len(xb)
        t = lambda a, dt=dtype: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
        xbar_np = np.concatenate(xbar)
        bodies = cls(
            xbar=t(xbar_np),
            u=t(np.concatenate([np.ones((len(xbar_np), 1)), xbar_np], 1)),
            faces=t(np.concatenate(faces), torch.int64),
            vertex_body=t(np.concatenate(vb), torch.int64),
            face_body=t(np.concatenate(fb), torch.int64),
            m4=t(np.stack(m4)),
            volume=t(vol),
            radius=t(rad),
            static=t(np.zeros(len(meshes), bool) if static is None else np.asarray(static, bool), torch.bool),
        )
        return bodies, t(identity_q(np.stack(coms)))

    def to(self, dtype=None, device=None) -> "AffineBodies":
        conv = lambda x: x.to(device=device or x.device, dtype=dtype if x.is_floating_point() and dtype else x.dtype)  # noqa: E731
        return AffineBodies(**{k: conv(v) for k, v in self.__dict__.items()})

    # ---------------------------------------------------------------- maps

    def positions(self, q: torch.Tensor) -> torch.Tensor:
        """World surface vertices x_i = Σ_k u_ik q_b[k]  (N, 3)."""
        return torch.einsum("nk,nkc->nc", self.u, q[self.vertex_body])

    def displacements(self, dq: torch.Tensor) -> torch.Tensor:
        """Δx_i = J_i Δq_b (same map, linear)."""
        return self.positions(dq)

    def reduce(self, g_x: torch.Tensor) -> torch.Tensor:
        """g_q,b = Σ_{i∈b} J_iᵀ g_i  → (B, 4, 3)."""
        out = g_x.new_zeros((self.num_bodies, 4, 3))
        out.index_add_(0, self.vertex_body, self.u[:, :, None] * g_x[:, None, :])
        return out
