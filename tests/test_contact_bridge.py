"""Phase 1.2: NeDO vertex contact projected to bodies: finite-difference checks + truncation."""
import numpy as np
import pytest
import torch
import trimesh

from rbdnedo.abd.bodies import AffineBodies
from rbdnedo.contact.nedo_bridge import ContactBridge, ContactParams, body_hessian_blocks
from rbdnedo.contact.truncation import truncate
from rbdnedo import metrics as M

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
