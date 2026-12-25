"""The float64 contact and friction terms of `ContactBridge` as Warp kernels.

Same formulas as the PyTorch versions (`ContactBridge.pair_state_torch`, `value_torch`, `gradient_torch`), which stay as
the reference the tests compare with. In PyTorch one evaluation is dozens of small GPU calls, and launching them took far
longer than the arithmetic; here it is one launch per term: candidate pairs, lagged friction pairs, ground.

The kernels that sum (`add_pairs`, `add_friction`, `add_ground`) add into shared entries in no fixed order, so their last
digit differs between runs. `mark_active` and `write_states` write one entry per pair and are repeatable bit for bit.
"""
from __future__ import annotations

import warp as wp

wp.set_module_options({"enable_backward": False})

F = wp.float64
V = wp.vec3d


@wp.struct
class Surface:
    """What does not change during a simulation: topology, rest lengths, contact parameters."""
    faces: wp.array(dtype=wp.vec3i)
    edges: wp.array(dtype=wp.vec2i)
    edge_len2: wp.array(dtype=F)
    radius: F
    stiffness: F
    mollifier: F


@wp.struct
class Candidates:
    """The pairs of one contact snapshot: entries 0 .. vt-1 are vertex–triangle, the rest edge–edge."""
    vertex: wp.array(dtype=wp.int32)
    face: wp.array(dtype=wp.int32)
    edge_a: wp.array(dtype=wp.int32)
    edge_b: wp.array(dtype=wp.int32)
    vt: wp.int32


@wp.struct
class Pair:
    active: wp.bool
    ids: wp.vec4i
    w: wp.vec4d         # separation = Σ_c w_c x_c
    n: V
    pen: F
    load: F
    energy: F
    cn: F
    e1: V               # energy_unmollified · ∂m/∂(edge vector) of the two edges; zero for vertex–triangle pairs
    e2: V


@wp.func
def ratio(a: F, b: F) -> F:
    if b == F(0.0):
        return a
    return a / b


@wp.func
def closest_on_triangle(p: V, a: V, b: V, c: V) -> V:
    """`pair_geometry.closest_point_triangle`, its regions tested from the highest priority to the lowest."""
    zero, one = F(0.0), F(1.0)
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = wp.dot(ab, ap), wp.dot(ac, ap)
    if d1 <= zero and d2 <= zero:
        return V(one, zero, zero)
    d3, d4 = wp.dot(ab, bp), wp.dot(ac, bp)
    if d3 >= zero and d4 <= d3:
        return V(zero, one, zero)
    vc = d1 * d4 - d3 * d2
    if vc <= zero and d1 >= zero and d3 <= zero:
        v = ratio(d1, d1 - d3)
        return V(one - v, v, zero)
    d5, d6 = wp.dot(ab, cp), wp.dot(ac, cp)
    if d6 >= zero and d5 <= d6:
        return V(zero, zero, one)
    vb = d5 * d2 - d1 * d6
    if vb <= zero and d2 >= zero and d6 <= zero:
        w = ratio(d2, d2 - d6)
        return V(one - w, zero, w)
    va = d3 * d6 - d5 * d4
    if va <= zero and d4 - d3 >= zero and d5 - d6 >= zero:
        w = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
        return V(zero, one - w, w)
    den = va + vb + vc
    v, w = ratio(vb, den), ratio(vc, den)
    return V(one - v - w, v, w)


@wp.func
def closest_on_edges(p1: V, q1: V, p2: V, q2: V) -> wp.vec2d:
    """`pair_geometry.closest_point_edge_edge`: (s, t)."""
    zero, one = F(0.0), F(1.0)
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = wp.dot(d1, d1), wp.dot(d2, d2), wp.dot(d2, r)
    c, b = wp.dot(d1, r), wp.dot(d1, d2)
    if a <= zero:
        a = one
    if e <= zero:
        e = one
    den = wp.dot(d1, d1) * wp.dot(d2, d2) - b * b
    s = zero
    if den > F(1.0e-18) * wp.dot(d1, d1) * wp.dot(d2, d2):
        s = wp.clamp((b * f - c * wp.dot(d2, d2)) / den, zero, one)
    t = (b * s + f) / e
    if t < zero:
        s = wp.clamp(-c / a, zero, one)
    elif t > one:
        s = wp.clamp((b - c) / a, zero, one)
    return wp.vec2d(s, wp.clamp(t, zero, one))


@wp.func
def evaluate(i: wp.int32, surface: Surface, cand: Candidates, x: wp.array(dtype=V)) -> Pair:
    zero, one, two = F(0.0), F(1.0), F(2.0)
    out = Pair()
    m = one                             # edge–edge mollifier and its derivative by the edge vectors
    d1, d2 = V(), V()
    if i < cand.vt:
        v, f = cand.vertex[i], surface.faces[cand.face[i]]
        out.ids = wp.vec4i(v, f[0], f[1], f[2])
        bary = closest_on_triangle(x[v], x[f[0]], x[f[1]], x[f[2]])
        out.w = wp.vec4d(one, -bary[0], -bary[1], -bary[2])
    else:
        ea, eb = cand.edge_a[i - cand.vt], cand.edge_b[i - cand.vt]
        a, b = surface.edges[ea], surface.edges[eb]
        out.ids = wp.vec4i(a[0], a[1], b[0], b[1])
        st = closest_on_edges(x[a[0]], x[a[1]], x[b[0]], x[b[1]])
        out.w = wp.vec4d(one - st[0], st[0], st[1] - one, -st[1])
        if surface.mollifier > zero:
            e1, e2 = x[a[1]] - x[a[0]], x[b[1]] - x[b[0]]
            cross = wp.cross(e1, e2)
            cc = wp.dot(cross, cross)
            limit = surface.mollifier * surface.edge_len2[ea] * surface.edge_len2[eb]
            z = wp.min(cc / limit, one)
            m = z * (two - z)
            if cc < limit:
                dz = (two - two * z) / limit
                d1 = two * dz * wp.cross(e2, cross)
                d2 = two * dz * wp.cross(cross, e1)
    sep = out.w[0] * x[out.ids[0]] + out.w[1] * x[out.ids[1]] + out.w[2] * x[out.ids[2]] + out.w[3] * x[out.ids[3]]
    d, r, k = wp.length(sep), surface.radius, surface.stiffness
    out.active = d < r and d > zero
    if out.active:
        pen = r - d
        raw = k * pen * pen * pen / (F(3.0) * r)
        out.n = sep / d
        out.pen = pen
        out.load = m * k * pen * pen / r
        out.energy = m * raw
        out.cn = m * two * k * pen / r
        out.e1 = raw * d1
        out.e2 = raw * d2
    return out


@wp.kernel
def mark_active(surface: Surface, cand: Candidates, x: wp.array(dtype=V), flag: wp.array(dtype=wp.bool)):
    i = wp.tid()
    flag[i] = evaluate(i, surface, cand, x).active


@wp.kernel
def write_states(surface: Surface, cand: Candidates, x: wp.array(dtype=V), index: wp.array(dtype=wp.int64),
                 ids: wp.array2d(dtype=wp.int64), w: wp.array(dtype=wp.vec4d), n: wp.array(dtype=V), pen: wp.array(dtype=F),
                 load: wp.array(dtype=F), energy: wp.array(dtype=F), cn: wp.array(dtype=F), extra: wp.array2d(dtype=V)):
    """The fields of `nedo_bridge.PairState` for the active pairs `index`."""
    k = wp.tid()
    p = evaluate(wp.int32(index[k]), surface, cand, x)
    for c in range(4):
        ids[k, c] = wp.int64(p.ids[c])
    w[k] = p.w
    n[k] = p.n
    pen[k] = p.pen
    load[k] = p.load
    energy[k] = p.energy
    cn[k] = p.cn
    extra[k, 0] = -p.e1
    extra[k, 1] = p.e1
    extra[k, 2] = -p.e2
    extra[k, 3] = p.e2


@wp.kernel
def add_pairs(surface: Surface, cand: Candidates, x: wp.array(dtype=V), want_gradient: wp.bool,
              energy: wp.array(dtype=F), g: wp.array(dtype=V)):
    p = evaluate(wp.tid(), surface, cand, x)
    if not p.active:
        return
    if not want_gradient:
        wp.atomic_add(energy, 0, p.energy)
        return
    wp.atomic_add(g, p.ids[0], -(p.w[0] * p.load) * p.n - p.e1)
    wp.atomic_add(g, p.ids[1], -(p.w[1] * p.load) * p.n + p.e1)
    wp.atomic_add(g, p.ids[2], -(p.w[2] * p.load) * p.n - p.e2)
    wp.atomic_add(g, p.ids[3], -(p.w[3] * p.load) * p.n + p.e2)


@wp.func
def friction(lam: F, ut: V, eps: F) -> wp.vec2d:
    """(work, force / slip) of NeDO's smoothed friction for the tangential slip ut; see `nedo_bridge._friction`."""
    slip = wp.length(ut)
    if slip < eps:
        q = slip / eps
        return wp.vec2d(lam * slip * q * (F(1.0) - q / F(3.0)), lam * (F(2.0) - q) / eps)
    return wp.vec2d(lam * (slip - eps / F(3.0)), lam / slip)


@wp.kernel
def add_friction(ids: wp.array2d(dtype=wp.int64), w: wp.array(dtype=wp.vec4d), n: wp.array(dtype=V), lam: wp.array(dtype=F),
                 eps: F, x: wp.array(dtype=V), x_start: wp.array(dtype=V), want_gradient: wp.bool,
                 energy: wp.array(dtype=F), g: wp.array(dtype=V)):
    k = wp.tid()
    rel = V()
    for c in range(4):
        v = ids[k, c]
        rel += w[k][c] * (x[v] - x_start[v])
    ut = rel - wp.dot(rel, n[k]) * n[k]
    f = friction(lam[k], ut, eps)
    if not want_gradient:
        wp.atomic_add(energy, 0, f[0])
        return
    for c in range(4):
        wp.atomic_add(g, ids[k, c], (w[k][c] * f[1]) * ut)


@wp.kernel
def add_ground(x: wp.array(dtype=V), x_start: wp.array(dtype=V), lam: wp.array(dtype=F), height: F, radius: F, stiffness: F,
               eps: F, up: wp.int32, want_gradient: wp.bool, energy: wp.array(dtype=F), g: wp.array(dtype=V)):
    i = wp.tid()
    pen = wp.max(radius - (x[i][up] - height), F(0.0))
    if pen == F(0.0) and lam[i] == F(0.0):
        return
    load = stiffness * pen * pen / radius
    ut = x[i] - x_start[i]
    ut[up] = F(0.0)
    f = friction(lam[i], ut, eps)
    if not want_gradient:
        wp.atomic_add(energy, 0, load * pen / F(3.0) + f[0])
        return
    force = f[1] * ut
    force[up] = -load
    wp.atomic_add(g, i, force)
