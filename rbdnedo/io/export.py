"""Per-frame affine body states to .npz (HANDOFF §7 Phase 1.5), plus the Houdini packed-prim convention.

File layout (all arrays float64 unless noted):
    names        (B,)  str     piece names, match the Houdini `name` attribute
    p            (S, B, 3)     translation of the body frame (world position of the rest centre of mass)
    A            (S, B, 3, 3)  affine matrix, column convention: x = p + A @ (x_rest − com_rest)
    com_rest     (B, 3)        rest centre of mass in world space
    rest_points  (N, 3)        rest surface vertices, world space
    faces        (F, 3) int    triangles (global vertex ids, outward wound)
    vertex_body  (N,)   int
    dt, fps      scalars       simulation step and playback rate of the stored frames
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..abd.bodies import AffineBodies


def piece_names(count: int, prefix: str = "piece") -> np.ndarray:
    return np.array([f"{prefix}{i}" for i in range(count)])


def save_rollout(path, bodies: AffineBodies, q: torch.Tensor, dt: float, *, stride: int = 1, names=None,
                 meta: dict | None = None) -> Path:
    """q: (S+1, B, 4, 3) states at step boundaries; every `stride`-th one is stored as a frame."""
    q = q[::stride].detach().double().cpu().numpy()
    q0 = q[0]
    xbar = bodies.xbar.double().cpu().numpy()
    vb = bodies.vertex_body.cpu().numpy()
    rest = q0[vb, 0] + np.einsum("nk,nkc->nc", xbar, q0[vb, 1:])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        names=piece_names(bodies.num_bodies) if names is None else np.asarray(names),
        p=q[:, :, 0], A=np.swapaxes(q[:, :, 1:], -1, -2),
        com_rest=q0[:, 0], rest_points=rest, faces=bodies.faces.cpu().numpy(), vertex_body=vb,
        dt=dt * stride, fps=1.0 / (dt * stride), meta=np.array(repr(meta or {})),
    )
    return path


def world_points(data, frame: int) -> np.ndarray:
    """Surface vertices at a stored frame, from the file contents alone."""
    vb = data["vertex_body"]
    rel = data["rest_points"] - data["com_rest"][vb]
    return data["p"][frame][vb] + np.einsum("nij,nj->ni", data["A"][frame][vb], rel)


def houdini_packed_transform(data, frame: int, pivot: np.ndarray):
    """(P (B,3), transform (B,3,3)) for packed primitives whose pivots (world, rest) are `pivot`.

    Houdini uses row vectors: a packed primitive draws its geometry at  x = P + (x_rest − pivot) @ M
    with M the `transform` intrinsic. Matching x = p + A (x_rest − com) gives M = Aᵀ and
    P = p + A (pivot − com).
    """
    A = data["A"][frame]
    P = data["p"][frame] + np.einsum("bij,bj->bi", A, pivot - data["com_rest"])
    return P, np.swapaxes(A, -1, -2)
