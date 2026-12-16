"""Metrics from HANDOFF §5.

All functions take numpy arrays so they work on saved rollouts (`rollout.npz`) as well as live state.
Positions are `(frames, verts, 3)`; `vertex_body` maps each vertex to its body id.
"""
from __future__ import annotations

import numpy as np
import warp as wp


# ---------------------------------------------------------------- residual

def relative_residual(grad_norms: np.ndarray) -> np.ndarray:
    """‖∇E(q_k)‖ / ‖∇E(q_0)‖ for one step's iterates."""
    g = np.asarray(grad_norms, np.float64)
    return g / max(g[0], 1e-300)


# ---------------------------------------------------------------- per-body fits

def best_fit_affine(rest: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares (A, p) with x ≈ A (rest - c_rest) + p, p = centroid of x."""
    r = rest - rest.mean(0)
    y = x - x.mean(0)
    sol, *_ = np.linalg.lstsq(r, y, rcond=None)  # r @ sol ≈ y  →  A = sol.T
    return sol.T, x.mean(0)


def rigidity_drift(rest: np.ndarray, positions: np.ndarray, vertex_body: np.ndarray) -> dict:
    """Per frame: max_b ‖A_bᵀA_b − I‖_F (best-fit affine), plus the non-affine residual.

    `nonaffine_rel` = RMS distance from the best-fit affine map / body radius: captures wobble that
    the affine fit cannot (bending, local dents), which the ABD solver will not have by construction.
    """
    bodies = np.unique(vertex_body)
    frames = positions.shape[0]
    orth = np.zeros((frames, len(bodies)))
    nonaff = np.zeros((frames, len(bodies)))
    eye = np.eye(3)
    for j, b in enumerate(bodies):
        ids = np.flatnonzero(vertex_body == b)
        r = rest[ids] - rest[ids].mean(0)
        radius = np.sqrt((r ** 2).sum(1).mean())
        pinv = np.linalg.pinv(r)  # (3, n)
        for f in range(frames):
            y = positions[f, ids] - positions[f, ids].mean(0)
            a = (pinv @ y).T
            orth[f, j] = np.linalg.norm(a.T @ a - eye)
            nonaff[f, j] = np.sqrt(((r @ a.T - y) ** 2).sum(1).mean()) / radius
    return {"orth_max": orth.max(1), "orth_per_body": orth, "nonaffine_rel_max": nonaff.max(1)}


def body_centroids(positions: np.ndarray, vertex_body: np.ndarray) -> np.ndarray:
    bodies = np.unique(vertex_body)
    return np.stack([positions[:, vertex_body == b].mean(1) for b in bodies], axis=1)  # (F, B, 3)


def stack_drift(positions: np.ndarray, vertex_body: np.ndarray, top_body: int, up_axis: int = 1) -> float:
    """Horizontal displacement of the top body's centroid between the first and last frame."""
    c = positions[:, vertex_body == top_body].mean(1)
    d = c[-1] - c[0]
    d[up_axis] = 0.0
    return float(np.linalg.norm(d))


def creep(positions: np.ndarray, vertex_body: np.ndarray, frame_dt: float, window: float = 2.0) -> float:
    """Mean body (centroid) speed over the last `window` seconds."""
    c = body_centroids(positions, vertex_body)
    n = max(2, int(round(window / frame_dt)) + 1)
    c = c[-n:]
    v = np.linalg.norm(np.diff(c, axis=0), axis=-1) / frame_dt
    return float(v.mean())


def vertex_masses(rest: np.ndarray, tets: np.ndarray, density: float) -> np.ndarray:
    """Lumped vertex masses (density · tet volume / 4), same lumping as NeDO's TetModelBuilder."""
    vol = np.linalg.det(rest[tets[:, 1:]] - rest[tets[:, :1]]) / 6
    m = np.zeros(len(rest))
    for k in range(4):
        np.add.at(m, tets[:, k], density * vol / 4)
    return m


def mechanical_energy(positions: np.ndarray, masses: np.ndarray, frame_dt: float, g: float = 9.81,
                      up_axis: int = 1) -> np.ndarray:
    """Per frame: Σ m (g·y + ½|v|²), v by central differences of the saved frames (ground at y = 0).

    Elastic energy is ignored, so this underestimates the true total; a rise above E(0) is therefore
    a lower bound on the energy the solver injected.
    """
    v = np.gradient(positions, frame_dt, axis=0)
    pe = g * (positions[..., up_axis] * masses).sum(-1)
    ke = 0.5 * ((v ** 2).sum(-1) * masses).sum(-1)
    return pe + ke


def effective_fps(ms_per_step: float, dt: float, render_hz: float = 60.0) -> float:
    """Rendered frames per wall-clock second at `render_hz` (substeps = 1/(dt·render_hz))."""
    sim_seconds_per_wall_second = dt / (ms_per_step * 1e-3)
    return sim_seconds_per_wall_second * render_hz


# ---------------------------------------------------------------- intersections

@wp.kernel(enable_backward=False)
def _tri_tri_count(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    face_body: wp.array[wp.int32],
    count: wp.array[wp.int32],
):
    t = wp.tid()
    a0 = points[faces[t, 0]]
    a1 = points[faces[t, 1]]
    a2 = points[faces[t, 2]]
    lo = wp.min(wp.min(a0, a1), a2)
    hi = wp.max(wp.max(a0, a1), a2)
    query = wp.mesh_query_aabb(mesh, lo, hi)
    f = int(0)
    while wp.mesh_query_aabb_next(query, f):
        if f > t and face_body[f] != face_body[t]:
            b0 = points[faces[f, 0]]
            b1 = points[faces[f, 1]]
            b2 = points[faces[f, 2]]
            if wp.intersect_tri_tri(a0, a1, a2, b0, b1, b2) != 0:
                wp.atomic_add(count, 0, 1)


@wp.kernel(enable_backward=False)
def _inside_depth(mesh: wp.uint64, points: wp.array[wp.vec3], mask: wp.array[wp.int32],
                  max_dist: float, depth: wp.array[float]):
    i = wp.tid()
    depth[i] = 0.0
    if mask[i] == 0:
        return
    q = wp.mesh_query_point_sign_winding_number(mesh, points[i], max_dist, 2.0, 0.5)
    if q.result and q.sign < 0.0:
        closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        depth[i] = wp.length(points[i] - closest)


def penetration_depths(points: np.ndarray, faces: np.ndarray, face_body: np.ndarray,
                       vertex_body: np.ndarray, device="cuda:0") -> np.ndarray:
    """Per vertex: depth inside *another* body's closed surface (0 if outside every other body).

    Uses one Warp mesh per body and a winding-number inside test, so it measures real overlap
    volume (in mm) rather than counting near-coplanar triangle pairs.
    """
    wp.init()
    pts = np.ascontiguousarray(points, np.float32)
    wpts = wp.array(pts, dtype=wp.vec3, device=device)
    surface = np.zeros(len(pts), bool)
    surface[np.unique(faces)] = True
    out = np.zeros(len(pts))
    tmp = wp.zeros(len(pts), dtype=float, device=device)
    for b in np.unique(face_body):
        f = np.ascontiguousarray(faces[face_body == b], np.int32)
        # Without support_winding_number Warp silently votes over three axis-aligned rays instead.
        mesh = wp.Mesh(points=wpts, indices=wp.array(f.ravel(), dtype=wp.int32, device=device),
                       support_winding_number=True)
        mask = wp.array((surface & (vertex_body != b)).astype(np.int32), dtype=wp.int32, device=device)
        wp.launch(_inside_depth, dim=len(pts), inputs=[mesh.id, wpts, mask, 1.0e3, tmp], device=device)
        out = np.maximum(out, tmp.numpy())
    return out


class IntersectionCounter:
    """Counts intersecting triangle pairs between different bodies (BVH + tri-tri test)."""

    def __init__(self, faces: np.ndarray, face_body: np.ndarray, device="cuda:0"):
        wp.init()
        self.device = device
        self.faces = wp.array(np.ascontiguousarray(faces, np.int32), dtype=wp.int32, device=device)
        self.flat = wp.array(np.ascontiguousarray(faces, np.int32).ravel(), dtype=wp.int32, device=device)
        self.face_body = wp.array(np.ascontiguousarray(face_body, np.int32), dtype=wp.int32, device=device)
        self.count = wp.zeros(1, dtype=wp.int32, device=device)
        self.mesh = None

    def __call__(self, points: np.ndarray) -> int:
        pts = wp.array(np.ascontiguousarray(points, np.float32), dtype=wp.vec3, device=self.device)
        if self.mesh is None:
            self.mesh = wp.Mesh(points=pts, indices=self.flat)
        else:
            self.mesh.points = pts
            self.mesh.refit()
        self.count.zero_()
        wp.launch(_tri_tri_count, dim=self.faces.shape[0],
                  inputs=[self.mesh.id, pts, self.faces, self.face_body, self.count], device=self.device)
        return int(self.count.numpy()[0])
