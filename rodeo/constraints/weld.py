"""Weld on contact: at a time `at`, glue every two bodies that touch, where they touch, at the pose they are in.

What an artist does after a crush in Houdini (glue the pieces that ended up in contact) to keep the crushed shape.
The pairs are the contacts the solver detected in the step that reaches `at` (vertex–face and edge–edge pairs within
the query radius, `rodeo.contact.nedo_bridge`): one glue bond per pair of bodies, at the touching vertex, or halfway
between the closest points of the two edges. A bond is glue as in `rodeo.io.scene.glue_columns`, for an `area`:
stiffness `stiffness_per_area` × area, rotation stiffness that × area / (4π), strength `strength_per_area` × area (inf:
never breaks), torque strength that × √(area/π) / 2. Made at the current pose, the bonds start with no force.

Until `at` the set adds nothing; `AbdProblem.end_step` calls `weld` after each step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .anchor import ConstraintSet


def _closest(p1, q1, p2, q2):
    """Closest points (n,3), (n,3) of the segments p1–q1 and p2–q2 (rows)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(1), (d2 * d2).sum(1), (d2 * r).sum(1)
    b, c = (d1 * d2).sum(1), (d1 * r).sum(1)
    denom = a * e - b * b
    s = np.clip(np.where(denom > 1e-12, (b * f - c * e) / np.where(denom > 1e-12, denom, 1.0), 0.0), 0.0, 1.0)
    t = np.where(e > 1e-12, (b * s + f) / np.where(e > 1e-12, e, 1.0), 0.0)
    t_clipped = np.clip(t, 0.0, 1.0)
    s = np.where(t != t_clipped, np.clip(np.where(a > 1e-12, (b * t_clipped - c) / np.where(a > 1e-12, a, 1.0), 0.0), 0.0, 1.0), s)
    return p1 + s[:, None] * d1, p2 + t_clipped[:, None] * d2


def touching_pairs(x, vertex_body, faces, edges, contacts, static=None):
    """(a, b, points): one (body a < body b, world point) per pair of different bodies in `contacts` (vertex_ids and
    face_ids, edge_a and edge_b); none with a static body."""
    x, vb = np.asarray(x, np.float64), np.asarray(vertex_body, np.int64)
    faces, edges = np.asarray(faces, np.int64), np.asarray(edges, np.int64)
    v, f = np.asarray(contacts.vertex_ids, np.int64), np.asarray(contacts.face_ids, np.int64)
    ea, eb = np.asarray(contacts.edge_a, np.int64), np.asarray(contacts.edge_b, np.int64)
    ba, bb, pts = [vb[v]], [vb[faces[f, 0]]], [x[v]]
    if len(ea):
        ca, cb = _closest(x[edges[ea, 0]], x[edges[ea, 1]], x[edges[eb, 0]], x[edges[eb, 1]])
        ba.append(vb[edges[ea, 0]])
        bb.append(vb[edges[eb, 0]])
        pts.append((ca + cb) / 2)
    ba, bb, pts = np.concatenate(ba), np.concatenate(bb), np.concatenate(pts).reshape(-1, 3)
    keep = ba != bb
    if static is not None:
        static = np.asarray(static, bool)
        keep &= ~static[ba] & ~static[bb]
    a, b, pts = np.minimum(ba, bb)[keep], np.maximum(ba, bb)[keep], pts[keep]
    _, first = np.unique(a * (vb.max() + 1) + b, return_index=True)
    return a[first], b[first], pts[first]


@dataclass
class WeldSet:
    at: float                           # [s]
    h: float                            # step [s]
    area: float = 0.01                  # [m²] per bond
    stiffness_per_area: float = 2.0e8   # [N/m³]
    strength_per_area: float = math.inf  # [Pa]
    step: int = 0
    set: ConstraintSet | None = None
    welded: int = 0                     # bonds made

    # the bonds, for solvers that cluster glued bodies (`block_descent.glued_pairs`); None until welded
    @property
    def active(self):
        return None if self.set is None else self.set.active

    @property
    def body_a(self):
        return None if self.set is None else self.set.body_a

    @property
    def body_b(self):
        return None if self.set is None else self.set.body_b

    @property
    def due(self) -> bool:
        return self.set is None and self.step * self.h >= self.at - 1e-9

    def weld(self, q, bodies, bridge, snapshot) -> int:
        """Make the bonds if `at` is reached and they are not made yet; the number made."""
        if not self.due or snapshot is None:
            return 0
        x = bodies.positions(q).detach().cpu().numpy()
        a, b, points = touching_pairs(x, bodies.vertex_body.cpu().numpy(), bridge.faces_i32.cpu().numpy(),
                                      bridge.edges_i32.cpu().numpy(), _numpy(snapshot.contacts), bodies.static.cpu().numpy())
        k = self.stiffness_per_area * self.area
        strength = self.strength_per_area * self.area
        r = math.sqrt(self.area / math.pi)
        self.set = ConstraintSet.build(q, a, b, points, stiffness=k, rest_length=0.0, rot_stiffness=k * r * r / 4,
                                       strength=strength, rot_strength=strength * r / 2) if len(a) else None
        self.welded = int(len(a))
        if self.set is None:            # nothing touched: never try again
            self.at = math.inf
        return self.welded

    # the term protocol of `AbdProblem` (nothing until welded)

    def begin_step(self, q):
        if self.set is not None:
            self.set.begin_step(q)

    def value(self, q, h):
        return self.set.value(q, h) if self.set is not None else torch.zeros((), dtype=q.dtype, device=q.device)

    def gradient(self, q, h):
        return self.set.gradient(q, h) if self.set is not None else torch.zeros_like(q)

    def hessian(self, q, h, *, psd=True):
        if self.set is not None:
            return self.set.hessian(q, h, psd=psd)
        n = q.shape[0]
        return (torch.zeros(n, 12, 12, dtype=q.dtype, device=q.device),
                torch.zeros(0, 2, dtype=torch.int64, device=q.device),
                torch.zeros(0, 12, 12, dtype=q.dtype, device=q.device))

    def update(self, q, h=None) -> int:
        self.step += 1
        return self.set.update(q, h) if self.set is not None else 0


def _numpy(contacts):
    class View:
        pass
    out = View()
    for name in ("vertex_ids", "face_ids", "edge_a", "edge_b"):
        value = getattr(contacts, name)
        setattr(out, name, value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value))
    return out
