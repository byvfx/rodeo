"""Batched closest points for contact pairs in torch (float64): point–triangle and edge–edge.

Same geometry as NeDO's `_vt_cull_and_closest` / `_ee_cull_and_closest` (Ericson, Real-Time Collision
Detection §5.1.5 / §5.1.9), but in double precision: NeDO evaluates gaps of ~0.1 mm from float32 world
positions (0.2 µm resolution at 2 m), which puts a noise floor of ~1 N on the contact gradient of a
20-box stack: too coarse for a reference solver.
"""
from __future__ import annotations

import torch


def _dot(a, b):
    return (a * b).sum(-1)


def closest_point_triangle(p, a, b, c):
    """Barycentric coordinates (P,3) of the point of triangle (a,b,c) closest to p."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    zero, one = torch.zeros_like(d1), torch.ones_like(d1)
    safe = lambda x: torch.where(x == 0, one, x)  # noqa: E731

    # face interior, then override with the Voronoi regions from lowest to highest priority
    den = safe(va + vb + vc)
    v, w = vb / den, vc / den
    bary = torch.stack([1 - v - w, v, w], -1)

    def override(mask, coords):
        nonlocal bary
        bary = torch.where(mask[:, None], torch.stack(coords, -1), bary)

    w_bc = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    override((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), [zero, 1 - w_bc, w_bc])
    w_ac = d2 / safe(d2 - d6)
    override((vb <= 0) & (d2 >= 0) & (d6 <= 0), [1 - w_ac, zero, w_ac])
    override((d6 >= 0) & (d5 <= d6), [zero, zero, one])
    v_ab = d1 / safe(d1 - d3)
    override((vc <= 0) & (d1 >= 0) & (d3 <= 0), [1 - v_ab, v_ab, zero])
    override((d3 >= 0) & (d4 <= d3), [zero, one, zero])
    override((d1 <= 0) & (d2 <= 0), [one, zero, zero])
    return bary


def closest_point_edge_edge(p1, q1, p2, q2, eps: float = 1e-18):
    """Parameters (s, t) of the closest points p1 + s(q1−p1) and p2 + t(q2−p2) of two segments."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = _dot(d1, d1), _dot(d2, d2), _dot(d2, r)
    c, b = _dot(d1, r), _dot(d1, d2)
    one = torch.ones_like(a)
    a_s, e_s = torch.where(a > 0, a, one), torch.where(e > 0, e, one)
    den = a * e - b * b
    parallel = den <= eps * a * e
    s = torch.where(parallel, torch.zeros_like(a), ((b * f - c * e) / torch.where(parallel, one, den)).clamp(0, 1))
    t = (b * s + f) / e_s
    s = torch.where(t < 0, (-c / a_s).clamp(0, 1), torch.where(t > 1, ((b - c) / a_s).clamp(0, 1), s))
    return s, t.clamp(0, 1)
