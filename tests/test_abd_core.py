"""Phase 1.1–1.2: rest moments, Jacobian, mass matrix, and body-space energy derivatives."""
import numpy as np
import pytest
import torch
import trimesh

from rodeo.abd.bodies import AffineBodies
from rodeo.abd.mass import jacobian, mass12
from rodeo.abd.rest_moments import mesh_moments
from rodeo.abd import energy_inertia as EI
from rodeo.abd import energy_orth as EO
from rodeo.scenes.voronoi import voronoi_box


@pytest.fixture(autouse=True)
def _float64_default():
    """Double precision for the derivative checks in this file only (NeDO's kernels need float32 defaults)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def box(extents, center=(0, 0, 0)):
    m = trimesh.creation.box(extents=extents)
    return np.asarray(m.vertices) + center, np.asarray(m.faces)


def test_unit_cube_mass_and_inertia():
    v, f = box([1, 1, 1], center=[0.3, -0.2, 2.0])
    mom = mesh_moments(v, f)
    assert mom.volume == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(mom.centroid, [0.3, -0.2, 2.0], atol=1e-12)
    np.testing.assert_allclose(mom.second_moment, np.eye(3) / 12, atol=1e-12)
    rho = 2.5
    np.testing.assert_allclose(mom.inertia_tensor(rho), rho * np.eye(3) / 6, atol=1e-12)  # m(a²+b²)/12


def test_box_inertia_analytic():
    a, b, c = 0.2, 0.5, 1.3
    mom = mesh_moments(*box([a, b, c]))
    m = a * b * c
    expect = m / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    np.testing.assert_allclose(mom.inertia_tensor(1.0), expect, rtol=1e-12, atol=1e-15)


def test_voronoi_chunk_moments_match_tet_quadrature():
    from rodeo.scenes.tetmesh import tetrahedralize_surface
    verts, faces = voronoi_box(10, (0.4, 0.3, 0.2), seed=3)[4]
    mom = mesh_moments(verts, faces)
    nodes, tets = tetrahedralize_surface(verts, faces, max_volume=1e-6)
    x = nodes[tets]  # (T, 4, 3)
    vol = np.linalg.det(x[:, 1:] - x[:, :1]) / 6
    cen = x.mean(1)
    assert vol.sum() == pytest.approx(mom.volume, rel=1e-9)
    np.testing.assert_allclose((vol[:, None] * cen).sum(0) / vol.sum(), mom.centroid, atol=1e-12)
    # exact per-tet second moment about centroid: V/20 (Σ v vᵀ + s sᵀ) with v relative, s = Σ v
    rel = x - mom.centroid
    s = rel.sum(1)
    sec = (vol[:, None, None] / 20 * (np.einsum("tvi,tvj->tij", rel, rel) + np.einsum("ti,tj->tij", s, s))).sum(0)
    np.testing.assert_allclose(sec, mom.second_moment, rtol=1e-9, atol=1e-15)


def test_jacobian_and_mass_matrix():
    rng = np.random.default_rng(0)
    xbar = rng.normal(size=(7, 3))
    J = jacobian(xbar)
    q = rng.normal(size=12)
    p, A = q[:3], q[3:].reshape(3, 3).T  # rows a1,a2,a3 -> columns
    np.testing.assert_allclose(J @ q, p + xbar @ A.T, atol=1e-12)
    # mass matrix from moments equals Σ m_i J_iᵀJ_i for a point-mass body with zero first moment
    m = rng.uniform(0.5, 2, size=7)
    xbar = xbar - (m[:, None] * xbar).sum(0) / m.sum()
    J = jacobian(xbar)
    M_direct = np.einsum("n,nci,ncj->ij", m, J, J)
    m4 = np.zeros((4, 4))
    m4[0, 0] = m.sum()
    m4[1:, 1:] = np.einsum("n,ni,nj->ij", m, xbar, xbar)
    np.testing.assert_allclose(mass12(m4), M_direct, atol=1e-12)


def _bodies():
    meshes = [box([0.1, 0.2, 0.3], [0, 0.5, 0]), box([0.3, 0.1, 0.1], [0.5, 0.2, 0.1])]
    bodies, q0 = AffineBodies.from_meshes(meshes, density=[1000.0, 2500.0], device="cpu", dtype=torch.float64)
    return bodies, q0


def test_positions_and_reduce_are_adjoint():
    bodies, q0 = _bodies()
    rng = torch.Generator().manual_seed(0)
    q = q0 + 0.1 * torch.randn(q0.shape, generator=rng)
    x = bodies.positions(q)
    # positions(q0) recovers the rest mesh placed at its COM
    assert torch.allclose(bodies.positions(q0) - q0[bodies.vertex_body, 0], bodies.xbar)
    g = torch.randn(x.shape, generator=rng)
    dq = torch.randn(q.shape, generator=rng)
    # <g, J dq> == <Jᵀ g, dq>
    assert torch.allclose((g * bodies.displacements(dq)).sum(), (bodies.reduce(g) * dq).sum())


def _fd_grad(f, q, eps=1e-6):
    g = torch.zeros_like(q)
    flat = q.reshape(-1)
    gf = g.reshape(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + eps
        fp = f(q).item()
        flat[i] = old - eps
        fm = f(q).item()
        flat[i] = old
        gf[i] = (fp - fm) / (2 * eps)
    return g


def test_inertia_gravity_orth_gradients():
    bodies, q0 = _bodies()
    rng = torch.Generator().manual_seed(1)
    q = q0 + 0.05 * torch.randn(q0.shape, generator=rng)
    qt = q0 + 0.05 * torch.randn(q0.shape, generator=rng)
    h = 1 / 120
    kv = 1e3 * bodies.volume
    f = lambda z: (EI.inertia_value(z, qt, bodies.m4, h) + EI.gravity_value(z, bodies.mass, 9.81)  # noqa: E731
                   + EO.orth_value(z, kv))
    g = (EI.inertia_gradient(q, qt, bodies.m4, h) + EI.gravity_gradient(q, bodies.mass, 9.81)
         + EO.orth_gradient(q, kv))
    torch.testing.assert_close(g, _fd_grad(f, q.clone()), rtol=1e-6, atol=1e-6)


def test_orth_and_inertia_hessians():
    bodies, q0 = _bodies()
    rng = torch.Generator().manual_seed(2)
    q = q0 + 0.1 * torch.randn(q0.shape, generator=rng)
    qt = q0.clone()
    h = 1 / 60
    kv = 10.0 * bodies.volume
    H = EO.orth_hessian(q, kv) + EI.inertia_hessian(bodies.m4, h)
    grad = lambda z: (EO.orth_gradient(z, kv) + EI.inertia_gradient(z, qt, bodies.m4, h))  # noqa: E731
    eps = 1e-6
    for b in range(bodies.num_bodies):
        Hfd = torch.zeros(12, 12)
        for j in range(12):
            dq = torch.zeros_like(q)
            dq[b].view(-1)[j] = eps
            Hfd[:, j] = ((grad(q + dq) - grad(q - dq))[b].reshape(-1)) / (2 * eps)
        torch.testing.assert_close(H[b], Hfd, rtol=1e-5, atol=1e-5)
    assert torch.allclose(H, H.transpose(1, 2))


def test_orth_zero_on_rotations_and_psd_projection():
    from scipy.spatial.transform import Rotation
    bodies, q0 = _bodies()
    q = q0.clone()
    q[:, 1:, :] = torch.as_tensor(Rotation.random(2, random_state=0).as_matrix()).transpose(1, 2)
    kv = bodies.volume
    assert EO.orth_value(q, kv).item() < 1e-20
    assert EO.orth_gradient(q, kv).abs().max().item() < 1e-12
    H = EO.orth_hessian(q + 0.3, kv)
    P = EO.project_psd(H)
    assert torch.linalg.eigvalsh(P).min().item() > -1e-9


def test_project_psd_falls_back_to_the_cpu_when_eigh_fails(monkeypatch):
    """cuSOLVER's batched eigh can fail to converge (2026-12-21); the projection then solves the blocks on the CPU."""
    torch.manual_seed(0)
    a = torch.randn(5, 12, 12, dtype=torch.float64)
    h = a + a.transpose(1, 2)
    expect = EO.project_psd(h)
    real, calls = torch.linalg.eigh, []

    def flaky(x):
        calls.append(x.device)
        if len(calls) == 1:
            raise torch.linalg.LinAlgError("failed to converge")
        return real(x)

    monkeypatch.setattr(torch.linalg, "eigh", flaky)
    got = EO.project_psd(h)
    assert len(calls) == 2 and torch.allclose(got, expect)
    assert bool((torch.linalg.eigvalsh(got) >= -1e-10).all())
