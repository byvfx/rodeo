"""Phase 1.2: NeDO vertex contact projected to bodies: finite-difference checks + truncation."""
import numpy as np
import pytest
import torch
import trimesh

from rodeo.abd.bodies import AffineBodies
from rodeo.contact.nedo_bridge import ContactBridge, ContactParams, body_hessian_blocks
from rodeo.contact.truncation import truncate
from rodeo import metrics as M

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="NeDO kernels need CUDA")
DT = 1 / 120


def box(extents, center, yaw=0.0, subdiv=1):
    m = trimesh.creation.box(extents=extents)
    for _ in range(subdiv):
        m = m.subdivide()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 1, 0]))
    return np.asarray(m.vertices) + center, np.asarray(m.faces)


def two_box_scene(gap_ground=0.001, gap_boxes=0.001, yaw=17.0):
    meshes = [box([0.1, 0.1, 0.1], [0, 0.05 + gap_ground, 0]),
              box([0.1, 0.1, 0.1], [0.012, 0.15 + gap_ground + gap_boxes, 0.007], yaw=yaw)]
    bodies, q0 = AffineBodies.from_meshes(meshes, density=1000.0, device="cuda", dtype=torch.float64)
    return bodies, q0


def fd_gradient(f, q, eps):
    g = torch.zeros_like(q)
    flat, gf = q.view(-1), g.view(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + eps
        fp = f(q)
        flat[i] = old - eps
        fm = f(q)
        flat[i] = old
        gf[i] = (fp - fm) / (2 * eps)
    return g


@pytest.mark.parametrize("friction,slip", [(0.0, 0.0), (0.6, 3e-5), (0.6, 4e-4)])
def test_contact_gradient_matches_finite_differences(friction, slip):
    bodies, q0 = two_box_scene()
    bridge = ContactBridge(bodies, q0, ContactParams(friction=friction), DT)
    q_start = q0.clone()
    q = q0.clone()
    q[1, 0, 0] += slip            # tangential slip of the top box relative to the step start
    q[1, 0, 2] -= 0.5 * slip
    q[0, 0, 0] -= 0.3 * slip      # and of the bottom box on the ground
    x_start = bodies.positions(q_start)
    snap = bridge.detect(bodies.positions(q))
    assert snap.contacts.vertex_ids.numel() + snap.contacts.edge_a.numel() > 0

    f = lambda z: bridge.value(bodies.positions(z), x_start, snap)  # noqa: E731
    assert f(q) > 0
    g = bodies.reduce(bridge.gradient(bodies.positions(q), x_start, snap).double())
    g_fd = fd_gradient(f, q.clone(), eps=2e-5)
    scale = g.abs().max().item()
    assert scale > 1e-3
    err = (g - g_fd).abs()
    if friction > 0:
        # NeDO's friction force is μ·load(x)·f1(slip) with the load held fixed in the gradient, while its
        # friction "energy" uses the current load: the field is not conservative. They agree only where
        # the load does not change, i.e. for tangential translations (p_x, p_z).
        err = err[:, 0, [0, 2]]
    assert err.max().item() < 0.03 * scale, (g, g_fd)


def test_no_self_contact_within_a_body_and_zero_without_contact():
    bodies, q0 = two_box_scene(gap_ground=0.05, gap_boxes=0.05)
    bridge = ContactBridge(bodies, q0, ContactParams(), DT)
    x = bodies.positions(q0)
    snap = bridge.detect(x)
    vb = bodies.vertex_body
    fb = bodies.face_body
    assert (vb[snap.contacts.vertex_ids.long()] != fb[snap.contacts.face_ids.long()]).all()
    assert bridge.value(x, x, snap) == 0.0
    assert bridge.gradient(x, x, snap).abs().max().item() == 0.0


def test_ground_hessian_matches_fd_of_gradient():
    # one box on the ground, no friction: the Gauss–Newton Hessian is exact (plane normal is constant)
    meshes = [box([0.1, 0.1, 0.1], [0, 0.0508, 0])]
    bodies, q0 = AffineBodies.from_meshes(meshes, density=1000.0, device="cuda", dtype=torch.float64)
    bridge = ContactBridge(bodies, q0, ContactParams(friction=0.0), DT)
    q = q0.clone()
    q[0, 1, 1] += 0.004  # tilt a little so penetrations differ per vertex
    x0 = bodies.positions(q0)
    snap = bridge.detect(bodies.positions(q))
    diag, off_i, off_b = body_hessian_blocks(bodies, bodies.positions(q), x0, bridge, snap, dtype=torch.float64)
    assert len(off_i) == 0
    grad = lambda z: bodies.reduce(bridge.gradient(bodies.positions(z), x0, snap).double()).reshape(-1)  # noqa: E731
    eps = 2e-5
    H = torch.zeros(12, 12, dtype=torch.float64, device="cuda")
    for j in range(12):
        dq = torch.zeros_like(q)
        dq.view(-1)[j] = eps
        H[:, j] = (grad(q + dq) - grad(q - dq)) / (2 * eps)
    scale = diag[0].abs().max().item()
    assert scale > 1.0
    assert (diag[0] - H).abs().max().item() < 0.03 * scale


def test_pair_hessian_is_symmetric_psd_and_tracks_fd():
    bodies, q0 = two_box_scene(gap_ground=0.05)  # only box–box contact
    bridge = ContactBridge(bodies, q0, ContactParams(friction=0.0), DT)
    x0 = bodies.positions(q0)
    snap = bridge.detect(x0)
    diag, off_i, off_b = body_hessian_blocks(bodies, x0, x0, bridge, snap, dtype=torch.float64)
    assert off_i.tolist() == [[0, 1]]
    full = torch.zeros(24, 24, dtype=torch.float64, device="cuda")
    full[:12, :12], full[12:, 12:] = diag[0], diag[1]
    full[:12, 12:], full[12:, :12] = off_b[0], off_b[0].T
    assert torch.allclose(full, full.T, atol=1e-9)
    assert torch.linalg.eigvalsh(full).min().item() > -1e-6 * full.abs().max().item()
    # translation rows/cols (normal ≈ constant under pure translation) must match FD closely
    grad = lambda z: bodies.reduce(bridge.gradient(bodies.positions(z), x0, snap).double()).reshape(-1)  # noqa: E731
    eps = 2e-5
    for j in (1, 13):  # p_y of body 0 and of body 1
        dq = torch.zeros_like(q0)
        dq.view(-1)[j] = eps
        col = (grad(q0 + dq) - grad(q0 - dq)) / (2 * eps)
        assert (col - full[:, j]).abs().max().item() < 0.1 * full[:, j].abs().max().item()


def test_body_truncation_keeps_bodies_rigid_and_apart():
    bodies, q0 = two_box_scene(gap_ground=0.003, gap_boxes=0.003)
    bridge = ContactBridge(bodies, q0, ContactParams(), DT)
    snap = bridge.detect(bodies.positions(q0))
    dq = torch.zeros_like(q0)
    dq[1, 0, 1] = -0.02       # top box tries to drop 20 mm through the bottom one
    dq[0, 0, 1] = -0.01       # bottom box tries to drop 10 mm through the ground
    q = q0
    for _ in range(4):  # each call covers at most γ = 85% of the remaining gap, so the gap stays > 0
        res = truncate(bodies, bridge, snap, q, dq)
        assert (res.alpha <= 1).all() and (res.alpha >= 0).all()
        # rigidity: A unchanged because dq only translates, and every vertex of a body moved equally
        q = res.q
        if res.needs_refresh:
            snap = bridge.detect(bodies.positions(q))
    x = bodies.positions(q).cpu().numpy()
    assert x[:, 1].min() > 0.0                                         # never below the ground
    depth = M.penetration_depths(x, bodies.faces.cpu().numpy(), bodies.face_body.cpu().numpy(),
                                 bodies.vertex_body.cpu().numpy())
    assert depth.max() == 0.0                                          # boxes never overlap
    assert q[0, 0, 1] < q0[0, 0, 1] - 0.002 and q[1, 0, 1] < q0[1, 0, 1] - 0.004  # but they did move
    assert torch.allclose(q[:, 1:], q0[:, 1:])


def test_float64_contact_matches_nedo_float32():
    """Our float64 re-evaluation must be the same energy as NeDO's own kernels (up to float32 noise)."""
    bodies, q0 = two_box_scene()
    bridge = ContactBridge(bodies, q0, ContactParams(friction=0.6, ee_mollifier=0.0), DT)
    q = q0.clone()
    q[1, 0, 0] += 2e-4
    q[0, 0, 2] -= 1e-4
    q[1, 2, 0] += 1e-3
    x0, x = bodies.positions(q0), bodies.positions(q)
    snap = bridge.detect(x)
    v64, v32 = bridge.value(x, x0, snap), bridge.value32(x, x0, snap)
    assert v64 > 0 and abs(v64 - v32) < 2e-2 * v64
    g64, g32 = bridge.gradient(x, x0, snap), bridge.gradient32(x, x0, snap).double()
    assert (g64 - g32).abs().max().item() < 2e-2 * g64.abs().max().item()
    r64, r32 = bodies.reduce(g64), bodies.reduce(g32)
    assert (r64 - r32).abs().max().item() < 2e-2 * r64.abs().max().item()


def test_closest_points_against_brute_force():
    from rodeo.contact.pair_geometry import closest_point_edge_edge, closest_point_triangle
    g = torch.Generator().manual_seed(0)
    p, a, b, c = (torch.randn(200, 3, generator=g, dtype=torch.float64) for _ in range(4))
    bary = closest_point_triangle(p, a, b, c)
    assert torch.allclose(bary.sum(1), torch.ones(200, dtype=torch.float64)) and (bary >= -1e-12).all()
    d = (p - (bary[:, :, None] * torch.stack([a, b, c], 1)).sum(1)).norm(dim=1)
    u = torch.linspace(0, 1, 201, dtype=torch.float64)
    uu, vv = torch.meshgrid(u, u, indexing="ij")
    keep = uu + vv <= 1
    uu, vv = uu[keep], vv[keep]
    pts = a[:, None] + uu[None, :, None] * (b - a)[:, None] + vv[None, :, None] * (c - a)[:, None]
    brute = (p[:, None] - pts).norm(dim=2).min(1).values
    assert (d <= brute + 1e-12).all() and (brute - d).max().item() < 2e-2
    s, t = closest_point_edge_edge(p, a, b, c)
    d = ((p + s[:, None] * (a - p)) - (b + t[:, None] * (c - b))).norm(dim=1)
    ss, tt = torch.meshgrid(u, u, indexing="ij")
    pa = p[:, None, None] + ss[None, :, :, None] * (a - p)[:, None, None]
    pb = b[:, None, None] + tt[None, :, :, None] * (c - b)[:, None, None]
    brute = (pa - pb).norm(dim=3).flatten(1).min(1).values
    assert (d <= brute + 1e-12).all() and (brute - d).max().item() < 2e-2


def test_lagged_friction_is_a_potential_with_exact_hessian():
    """With friction lagged at the step start, ∇E matches FD of E in every component, and the body
    Hessian matches FD of the gradient up to the dropped distance-curvature term of the normal part."""
    bodies, q0 = two_box_scene()
    bridge = ContactBridge(bodies, q0, ContactParams(friction=0.6), DT)
    x0 = bodies.positions(q0)
    snap = bridge.detect(x0)
    lag = bridge.friction_lag(x0, snap)
    assert lag.lam.max().item() > 0 and lag.ground_lam.max().item() > 0
    q = q0.clone()
    q[1, 0, 0] += 3e-5
    q[1, 0, 2] -= 2e-5
    q[0, 0, 0] -= 1e-5
    q[1, 3, 0] += 2e-4
    f = lambda z: bridge.value(bodies.positions(z), x0, snap, lag)  # noqa: E731
    grad = lambda z: bodies.reduce(bridge.gradient(bodies.positions(z), x0, snap, lag))  # noqa: E731
    g = grad(q)
    g_fd = fd_gradient(f, q.clone(), eps=1e-7)
    assert (g - g_fd).abs().max().item() < 1e-5 * g.abs().max().item()

    diag, off_i, off_b = body_hessian_blocks(bodies, bodies.positions(q), x0, bridge, snap, lag, dtype=torch.float64)
    full = torch.zeros(24, 24, dtype=torch.float64, device="cuda")
    full[:12, :12], full[12:, 12:] = diag[0], diag[1]
    full[:12, 12:], full[12:, :12] = off_b[0], off_b[0].T
    assert torch.linalg.eigvalsh(full).min().item() > -1e-9 * full.abs().max().item()
    eps = 1e-8
    fd = torch.zeros_like(full)
    for j in range(24):
        dq = torch.zeros_like(q)
        dq.view(-1)[j] = eps
        fd[:, j] = (grad(q + dq) - grad(q - dq)).reshape(-1) / (2 * eps)
    assert (fd - fd.T).abs().max().item() < 1e-4 * fd.abs().max().item()       # a true potential
    assert (fd - full).abs().max().item() < 0.05 * full.abs().max().item()


def test_secant_friction_hessian_bounds_the_sliding_contact():
    """A top box sliding 1 mm: the exact friction Hessian has no stiffness along the slip. The secant one is at
    least the exact one in every direction, and its quadratic model never lies below the friction work."""
    bodies, q0 = two_box_scene()
    bridge = ContactBridge(bodies, q0, ContactParams(friction=0.6), DT)
    x0 = bodies.positions(q0)
    snap = bridge.detect(x0)
    lag = bridge.friction_lag(x0, snap)
    q = q0.clone()
    q[1, 0, 0] += 1e-3
    dense = []
    for secant in (False, True):
        diag, _, off = body_hessian_blocks(bodies, bodies.positions(q), x0, bridge, snap, lag, dtype=torch.float64, secant_friction=secant)
        h = torch.zeros(24, 24, dtype=torch.float64, device="cuda")
        h[:12, :12], h[12:, 12:], h[:12, 12:], h[12:, :12] = diag[0], diag[1], off[0], off[0].T
        dense.append(h)
    exact, secant = dense
    slip = torch.zeros(24, dtype=torch.float64, device="cuda")
    slip[12] = 1.0                                                      # the top box along x, its way of sliding
    over, curv = bridge._friction_eval(lag, bodies.positions(q), x0)[0][2:4]
    assert curv.abs().max().item() == 0.0 and over.sum().item() > 0     # every pair slides: no friction stiffness in `exact`
    assert abs(float(slip @ (secant - exact) @ slip) / float(over.sum()) - 1) < 0.05
    assert torch.linalg.eigvalsh(secant - exact).min().item() > -1e-9 * secant.abs().max().item()

    work = lambda z: float(bridge._friction_eval(lag, bodies.positions(z), x0)[0][0].sum())  # noqa: E731
    zero = torch.zeros_like(q)
    for step in (-3e-3, -1e-3, -5e-4, 5e-4, 3e-3):                      # through rest and on
        d = zero.clone()
        d[1, 0, 0] = step
        pair = bridge._friction_eval(lag, bodies.positions(q), x0)[0]
        rel = (lag.w[:, :, None] * bodies.displacements(d)[lag.ids]).sum(1)
        rel = rel - (rel * lag.n).sum(1, keepdim=True) * lag.n
        model = work(q) + float((pair[1] * rel).sum()) + 0.5 * float((pair[2] * (rel * rel).sum(1)).sum())
        assert work(q + d) <= model + 1e-12


def test_edge_edge_mollifier_removes_parallel_edge_kink():
    """Aligned boxes: every edge–edge pair is parallel. Tilting the top box, the jump between one-sided
    FD slopes of the energy stays put as h → 0 without the mollifier (a kink) and vanishes ∝ h with it."""
    def slope_jump(eps_x, h):
        meshes = [box([0.1, 0.1, 0.1], [0, 0.2, 0]), box([0.1, 0.1, 0.1], [0, 0.3012, 0])]
        bodies, q0 = AffineBodies.from_meshes(meshes, density=1000.0, device="cuda", dtype=torch.float64)
        bridge = ContactBridge(bodies, q0, ContactParams(friction=0.0, ground_y=None, ee_mollifier=eps_x), DT)
        x0 = bodies.positions(q0)
        snap = bridge.detect(x0)

        def f(t):
            q = q0.clone()
            q[1, 1, 1] += t      # tilt the top box about the horizontal z axis
            q[1, 2, 0] -= t
            return bridge.value(bodies.positions(q), x0, snap)
        return abs((f(h) - f(0)) / h - (f(0) - f(-h)) / h)

    assert slope_jump(1e-3, 1e-7) < 0.2 * slope_jump(1e-3, 1e-6)
    coarse, fine = slope_jump(0.0, 1e-6), slope_jump(0.0, 1e-7)
    assert fine > 1e-4 and fine > 0.5 * coarse


def test_no_collide_filters_cover_both_bodies_of_a_pair():
    from rodeo.contact.nedo_bridge import _same_body_filters
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    edges = np.array([[0, 1], [1, 2], [3, 4], [4, 5], [6, 7]])
    body = np.repeat([0, 1, 2], 3)
    vt0, ee0 = _same_body_filters(faces, edges, body)
    vt, ee = _same_body_filters(faces, edges, body, [(1, 0), (0, 1), (2, -1)])
    assert set(vt0) < set(vt) and set(ee0) < set(ee) and (np.diff(vt) > 0).all() and (np.diff(ee) > 0).all()
    cross_vt = {v * 3 + f for v in (0, 1, 2) for f in (1,)} | {v * 3 + f for v in (3, 4, 5) for f in (0,)}
    cross_ee = {a * 5 + b for a in (0, 1) for b in (2, 3)} | {a * 5 + b for a in (2, 3) for b in (0, 1)}
    assert set(vt) - set(vt0) == cross_vt and set(ee) - set(ee0) == cross_ee    # body 2 keeps colliding
