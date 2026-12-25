"""The Warp contact kernels (`rodeo/contact/pair_kernels.py`) against the same formulas in PyTorch."""
from dataclasses import fields

import numpy as np
import pytest
import torch
import trimesh

from rodeo.abd.bodies import AffineBodies
from rodeo.contact.nedo_bridge import ContactBridge, ContactPairs, ContactParams, ContactSnapshot, PairState
from rodeo.solvers.common import set_deterministic

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="NeDO kernels need CUDA")
DT = 1 / 120


def _box(center, yaw=0.0):
    m = trimesh.creation.box(extents=[0.1, 0.1, 0.1]).subdivide()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 1, 0]))
    return np.asarray(m.vertices) + center, np.asarray(m.faces)


def _bridge(**params):
    """A yawed box on an aligned pair of boxes, 1 mm gaps: corner, edge, face and parallel-edge contacts, and the ground."""
    meshes = [_box([0, 0.051, 0]), _box([0.1015, 0.051, 0]), _box([0.03, 0.152, 0.007], yaw=17.0)]
    bodies, q0 = AffineBodies.from_meshes(meshes, density=1000.0, device="cuda", dtype=torch.float64)
    return bodies, q0, ContactBridge(bodies, q0, ContactParams(**params), DT)


def _close(a, b, tol=1e-10):
    scale = max(float(b.abs().max()), 1e-300) if b.numel() else 1.0
    return a.shape == b.shape and (not b.numel() or float((a - b).abs().max()) <= tol * scale)


def _same_state(a, b):
    assert torch.equal(a.ids, b.ids)
    for f in fields(a):
        assert _close(getattr(a, f.name).double(), getattr(b, f.name).double()), f.name


@pytest.mark.parametrize("mollifier", [0.0, 1e-3])
def test_every_kind_of_pair_matches_pytorch(mollifier):
    """Random pairs of random triangles and edges with a contact radius so large that all are active, so every
    region of the closest-point functions is used; the edges include parallel, crossing and shared ones."""
    bodies, _, bridge = _bridge(radius=50.0, stiffness=3.0, ee_mollifier=mollifier, ground_y=None)
    gen = torch.Generator().manual_seed(0)
    nv, nf, ne = len(bodies.xbar), len(bridge.faces_i32), len(bridge.edges_i32)
    draw = lambda n: torch.randint(0, n, (20_000,), generator=gen, dtype=torch.int32).cuda()  # noqa: E731
    x = torch.randn(nv, 3, generator=gen, dtype=torch.float64).cuda()
    x[: nv // 3] = torch.round(x[: nv // 3])                    # a coarse grid: parallel and coincident edges, zero distances
    corner = x[bridge.faces_i32.long()]                         # a collapsed triangle has no interior to be closest to
    area = torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]).norm(dim=1)
    face = draw(nf)
    face = face[area[face.long()] > 0]
    snap = ContactSnapshot(x.float(), ContactPairs(draw(nv)[: len(face)], face, draw(ne), draw(ne)))
    # Touching pairs have no normal: whether rounding puts them at 0 (not active) or at 1e-15 is chance, so leave them out.
    apart = lambda s: PairState(**{f.name: getattr(s, f.name)[s.pen < 50.0 - 1e-9] for f in fields(s)})  # noqa: E731
    st, ref = apart(bridge.pair_state(x, snap)), apart(bridge.pair_state_torch(x, snap))
    assert len(face) > 15_000 and 30_000 < len(ref.ids) < 40_000
    interior = (ref.w[:, 1:] < -1e-9).all(1).sum()
    assert interior > 500
    _same_state(st, ref)


@pytest.mark.parametrize("slip", [0.0, 3e-5, 1e-3])
@pytest.mark.parametrize("lagged", [True, False])
def test_value_and_gradient_match_pytorch(slip, lagged):
    bodies, q0, bridge = _bridge(friction=0.6)
    x0 = bodies.positions(q0)
    snap = bridge.detect(x0)
    q = q0.clone()
    q[2, 0, 0] += slip
    q[0, 0, 2] -= 0.4 * slip
    q[2, 2, 0] += 1e-3                                          # and a little tilt
    x = bodies.positions(q)
    lag = bridge.friction_lag(x0, snap) if lagged else None
    st = bridge.pair_state(x, snap)
    assert len(st.ids) > 20 and float(st.extra.abs().max()) > 0  # some edge–edge pairs are in the mollified range
    _same_state(st, bridge.pair_state_torch(x, snap))
    v, ref = bridge.value(x, x0, snap, lag), bridge.value_torch(x, x0, snap, lag)
    assert ref > 0 and abs(v - ref) < 1e-12 * ref
    assert _close(bridge.gradient(x, x0, snap, lag), bridge.gradient_torch(x, x0, snap, lag))


def test_no_pairs_and_no_ground():
    bodies, q0, bridge = _bridge(ground_y=None)
    x = bodies.positions(q0)
    none = torch.zeros(0, dtype=torch.int32, device="cuda")
    snap = ContactSnapshot(x.float(), ContactPairs(none, none, none, none))
    assert len(bridge.pair_state(x, snap).ids) == 0
    assert bridge.value(x, x, snap) == 0.0
    assert float(bridge.gradient(x, x, snap).abs().max()) == 0.0


def test_a_new_snapshot_replaces_the_pairs_of_the_last_one():
    bodies, q0, bridge = _bridge(ground_y=None, friction=0.0)
    x = bodies.positions(q0)
    snap = bridge.detect(x)
    full = bridge.value(x, x, snap)
    c = snap.contacts
    half = ContactSnapshot(snap.reference, c.select(torch.arange(len(c.vertex_ids), device="cuda") % 2 == 0,
                                                    torch.zeros(len(c.edge_a), dtype=torch.bool, device="cuda")))
    part = bridge.value(x, x, half)
    assert 0 < part < full and abs(part - bridge.value_torch(x, x, half)) < 1e-12 * full
    assert abs(bridge.value(x, x, snap) - full) < 1e-12 * full


def test_deterministic_mode_is_repeatable():
    bodies, q0, bridge = _bridge()
    x0 = bodies.positions(q0)
    snap = bridge.detect(x0)
    set_deterministic(True)
    try:
        g, v, st = bridge.gradient(x0, x0, snap), bridge.value(x0, x0, snap), bridge.pair_state(x0, snap)
        for _ in range(10):
            assert torch.equal(bridge.gradient(x0, x0, snap), g) and bridge.value(x0, x0, snap) == v
            again = bridge.pair_state(x0, snap)
            assert all(torch.equal(getattr(st, f.name), getattr(again, f.name)) for f in fields(st))
    finally:
        set_deterministic(False)
