"""Stretch step of the body network solver against the whole body Hessian block (`stretch_step_coupled`)."""
import torch

from rodeo.abd import energy_orth as EO
from rodeo.nn.rigid_basis import rodrigues, split_gradient, stretch_basis, stretch_step, stretch_step_coupled

DT = torch.float64


def rotations(count, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.zeros((count, 4, 3), dtype=DT)
    q[:, 0] = torch.randn((count, 3), generator=g, dtype=DT)
    q[:, 1:] = rodrigues(torch.randn((count, 3), generator=g, dtype=DT)).transpose(1, 2)  # rows = columns of R
    return q, g


def test_orthogonality_alone_gives_the_old_step():
    q, g = rotations(5)
    kv = torch.rand(5, generator=g, dtype=DT) * 1e5 + 1e4
    grad = torch.randn((5, 4, 3), generator=g, dtype=DT)
    _, _, stretch = split_gradient(q, grad)
    old = stretch_step(stretch, kv)
    new = stretch_step_coupled(q, stretch, EO.orth_hessian(q, kv))
    assert torch.allclose(new, old, rtol=1e-9, atol=1e-12 * float(old.abs().max()))


def test_step_is_stationary_for_the_quadratic_model():
    """After the step the model gradient g + H δq has no component along any stretch direction."""
    q, g = rotations(4, seed=1)
    kv = torch.full((4,), 1e5, dtype=DT)
    extra = torch.randn((4, 12, 12), generator=g, dtype=DT)
    hessian = EO.orth_hessian(q, kv) + 3e4 * extra @ extra.transpose(1, 2)        # contact-like, comparable size
    grad = torch.randn((4, 4, 3), generator=g, dtype=DT)
    _, _, stretch = split_gradient(q, grad)
    s = stretch_step_coupled(q, stretch, hessian)
    assert torch.allclose(s, s.transpose(1, 2))
    dq = torch.zeros_like(q)
    dq[:, 1:] = q[:, 1:] @ s.transpose(1, 2)                                       # δa_k = S a_k
    model = grad + (hessian @ dq.reshape(4, 12, 1)).reshape(4, 4, 3)
    _, _, left = split_gradient(q, model)
    along = torch.einsum("mij,bij->bm", stretch_basis(DT, "cpu"), left)
    assert float(along.abs().max()) < 1e-9 * float(stretch.abs().max())


def test_added_stiffness_shortens_the_step():
    """The failure this replaces: with stiffness beyond the orthogonality term the old step overshoots."""
    q, g = rotations(1, seed=2)
    kv = torch.full((1,), 1e5, dtype=DT)
    grad = torch.randn((1, 4, 3), generator=g, dtype=DT)
    _, _, stretch = split_gradient(q, grad)
    stiff = EO.orth_hessian(q, kv) + 2e6 * torch.eye(12, dtype=DT)
    assert float(stretch_step_coupled(q, stretch, stiff).norm()) < 0.5 * float(stretch_step(stretch, kv).norm())
