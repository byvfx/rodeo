"""Block descent's conjugate-gradient inner solve and its cluster correction, on a chain of glued bodies."""
import torch

from rodeo.solvers.block_descent import ClusterCorrection, cg_solve, off_diagonal_product
from rodeo.solvers.newton import assemble_dense


def chain(n=40, mass=1.0, stiffness=1.0e3, seed=0):
    """n bodies in a row, each glued to the next by a stiff bond between their positions: a small inertia
    block per body, a large coupling. Returns q, diag, off_index, off_blocks (blocks as the solvers use them)."""
    gen = torch.Generator().manual_seed(seed)
    q = torch.zeros(n, 4, 3, dtype=torch.float64)
    q[:, 0, 0] = torch.arange(n, dtype=torch.float64)
    q[:, 1:] = torch.eye(3, dtype=torch.float64) + 0.05 * torch.randn(n, 3, 3, generator=gen, dtype=torch.float64)
    bond = torch.zeros(12, 12, dtype=torch.float64)
    bond[:3, :3] = stiffness * torch.eye(3, dtype=torch.float64)
    diag = mass * torch.eye(12, dtype=torch.float64).repeat(n, 1, 1)
    diag[:-1] += bond
    diag[1:] += bond
    off_index = torch.stack([torch.arange(n - 1), torch.arange(1, n)], dim=1)
    off_blocks = (-bond).repeat(n - 1, 1, 1)
    rhs = torch.randn(n, 12, generator=gen, dtype=torch.float64)
    return q, diag, off_index, off_blocks, rhs


def test_off_diagonal_product_matches_the_dense_matrix():
    q, diag, off_i, off_b, x = chain(8)
    dense = assemble_dense(diag, off_i, off_b)
    ours = torch.einsum("bij,bj->bi", diag, x) + off_diagonal_product(off_i, off_b, x)
    assert torch.allclose(ours.reshape(-1), dense @ x.reshape(-1), atol=1e-12)


def test_cg_matches_the_direct_solve():
    q, diag, off_i, off_b, rhs = chain()
    exact = torch.linalg.solve(assemble_dense(diag, off_i, off_b), rhs.reshape(-1)).reshape(rhs.shape)
    for coarse in (None, ClusterCorrection(q, diag, off_i, off_b, off_i)):
        x, _ = cg_solve(diag, off_i, off_b, rhs, iters=500, tol=1e-12, coarse=coarse)
        assert torch.allclose(x, exact, rtol=1e-8, atol=1e-10)


def test_cluster_correction_solves_a_whole_cluster_motion_in_one_step():
    q, diag, off_i, off_b, _ = chain()
    coarse = ClusterCorrection(q, diag, off_i, off_b, off_i)
    assert coarse.count == 1
    shift = torch.zeros(len(q), 12, dtype=torch.float64)
    shift[:, :3] = torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64)      # the chain translates as one piece
    rhs = torch.einsum("bij,bj->bi", diag, shift) + off_diagonal_product(off_i, off_b, shift)
    assert torch.allclose(coarse(rhs), shift, atol=1e-8)


def test_cluster_correction_cuts_the_iterations():
    q, diag, off_i, off_b, _ = chain(n=60, stiffness=1.0e4)
    rhs = torch.zeros(60, 12, dtype=torch.float64)
    rhs[:, 2] = -1.0                                                        # the same load on every body
    _, plain = cg_solve(diag, off_i, off_b, rhs, iters=500, tol=1e-6)
    _, two_level = cg_solve(diag, off_i, off_b, rhs, iters=500, tol=1e-6,
                            coarse=ClusterCorrection(q, diag, off_i, off_b, off_i))
    assert 3 * two_level <= plain


def test_bodies_on_their_own_get_no_cluster():
    q, diag, off_i, off_b, rhs = chain(6)
    pairs = torch.tensor([[0, 1], [1, 2]])                                  # bodies 3, 4, 5 are not glued
    coarse = ClusterCorrection(q, diag, off_i, off_b, pairs)
    assert coarse.count == 1 and coarse.members.tolist() == [0, 1, 2]
    assert torch.count_nonzero(coarse(rhs)[3:]) == 0
    none = ClusterCorrection(q, diag, off_i, off_b, torch.empty((0, 2), dtype=torch.long))
    assert none.count == 0 and torch.count_nonzero(none(rhs)) == 0


def test_a_cut_short_solve_still_descends():
    q, diag, off_i, off_b, rhs = chain()
    x, done = cg_solve(diag, off_i, off_b, rhs, iters=2, tol=1e-12)
    assert done == 2 and float((x * rhs).sum()) > 0.0                       # rhs = −g, so g·d < 0


def test_auto_friction_switches_after_an_iteration_that_does_not_halve_the_residual(monkeypatch):
    """As in Newton: start with the secant friction Hessian, change after every iteration that leaves more than half."""
    from types import SimpleNamespace

    from rodeo.solvers import block_descent as bd
    residuals = iter([80.0, 30.0, 20.0, 1e-9])                # after each iteration; the start is 100
    asked = []

    def direction(problem, q, g, *, secant_friction, **_):
        asked.append(secant_friction)
        return torch.zeros_like(q), True

    def update(problem, q, g, d, **_):
        return q + 1.0, torch.full_like(g, next(residuals)), torch.ones(len(q)), 1.0, True

    monkeypatch.setattr(bd, "cg_direction", direction)
    monkeypatch.setattr(bd, "globalized_update", update)
    monkeypatch.setattr(bd, "coupled_groups", lambda n, coupling: None)
    problem = SimpleNamespace(gradient=lambda q: torch.full_like(q, 100.0), residual=lambda g: float(g.flatten()[0]),
                              force_scale=1.0, coupling=None)
    _, log = bd.solve_step(problem, torch.zeros(2, 4, 3), inner="cg", secant_friction="auto", max_iters=10)
    assert asked == [True, False, False, True] and log.status == "converged"


def test_a_stalled_step_is_solved_again_from_its_start_with_a_tighter_inner_solve(monkeypatch):
    from types import SimpleNamespace

    from rodeo.solvers import block_descent as bd
    outcomes = iter([(5.0, False), (60.0, True), (2.0 ** -16, True)])    # residual and ok after each update: stalls, then converges
    tolerances, refreshed = [], []

    def direction(problem, q, g, *, tol, iters, **_):
        tolerances.append((tol, iters))
        return torch.ones_like(q), True

    def update(problem, q, g, d, **_):
        res, ok = next(outcomes)
        return q + 1.0, torch.full_like(g, res), torch.ones(len(q)), 1.0, ok

    monkeypatch.setattr(bd, "cg_direction", direction)
    monkeypatch.setattr(bd, "globalized_update", update)
    monkeypatch.setattr(bd, "coupled_groups", lambda n, coupling: None)
    problem = SimpleNamespace(gradient=lambda q: torch.full_like(q, 100.0), residual=lambda g: float(g.flatten()[0]),
                              force_scale=1.0, coupling=None, refresh=lambda q: refreshed.append(q.clone()))
    q0 = torch.zeros(2, 4, 3)
    q, log = bd.solve_step(problem, q0, inner="cg", cg_tol=1e-2, cg_iters=30, max_iters=10)
    assert tolerances == [(1e-2, 30), (1e-4, 120), (1e-4, 120)]
    assert len(refreshed) == 1 and torch.equal(refreshed[0], q0)     # contacts found again at the step's start
    assert torch.equal(q, q0 + 2.0) and log.status == "converged" and log.retries == 1
    assert log.residual == [100.0, 5.0, 100.0, 60.0, 2.0 ** -16]


def test_no_retry_without_conjugate_gradients_or_when_disabled(monkeypatch):
    from types import SimpleNamespace

    from rodeo.solvers import block_descent as bd
    monkeypatch.setattr(bd, "cg_direction", lambda *a, **k: (torch.ones(2, 4, 3), True))
    monkeypatch.setattr(bd, "block_direction", lambda *a, **k: (torch.ones(2, 4, 3), True))
    monkeypatch.setattr(bd, "globalized_update", lambda problem, q, g, d, **_: (q, g, torch.ones(len(q)), 0.0, False))
    monkeypatch.setattr(bd, "coupled_groups", lambda n, coupling: None)
    problem = SimpleNamespace(gradient=lambda q: torch.full_like(q, 100.0), residual=lambda g: float(g.flatten()[0]),
                              force_scale=1.0, coupling=None, refresh=lambda q: None)
    for kw in ({"inner": "sweep"}, {"inner": "cg", "retries": 0}):
        _, log = bd.solve_step(problem, torch.zeros(2, 4, 3), max_iters=5, **kw)
        assert log.status == "stalled" and log.retries == 0
