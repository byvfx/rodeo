"""Globalized update: the per-group fallback when per-body truncation turns a descent step into an ascent."""
import torch

from rodeo.contact.truncation import Truncation
from rodeo.solvers.common import coupled_groups, globalized_update


class Quadratic:
    """E(q) = ½ qᵀH q − b·q over 3 'bodies' (one scalar each, stored as (3,4,3) with one live entry);
    bodies 0 and 1 are coupled, body 2 is on its own. `alpha` is the truncation it reports."""

    def __init__(self, alpha):
        self.h = torch.tensor([[2.0, 1.9, 0.0], [1.9, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
        self.b = torch.tensor([1.0, 1.5, 1.0], dtype=torch.float64)
        self.alpha = torch.tensor(alpha, dtype=torch.float64)

    def _x(self, q):
        return q[:, 0, 0]

    def value(self, q):
        x = self._x(q)
        return float(0.5 * x @ self.h @ x - self.b @ x)

    def gradient(self, q):
        g = torch.zeros_like(q)
        g[:, 0, 0] = self.h @ self._x(q) - self.b
        return g

    @staticmethod
    def residual(g):
        return float(g.norm())

    def truncate(self, q, d):
        return Truncation(q + self.alpha[:, None, None] * d, self.alpha, False)

    def refresh(self, q):
        pass


def _newton(problem, q):
    g = problem.gradient(q)
    d = torch.zeros_like(q)
    d[:, 0, 0] = torch.linalg.solve(problem.h, -g[:, 0, 0])
    return g, d


def test_coupled_groups():
    pairs = torch.tensor([[0, 1], [3, 4], [1, 2]])
    label = coupled_groups(6, pairs)
    assert label[0] == label[1] == label[2] and label[3] == label[4]
    assert len({int(label[0]), int(label[3]), int(label[5])}) == 3
    assert coupled_groups(3, torch.empty((0, 2), dtype=torch.long)).tolist() == [0, 1, 2]


def test_unequal_truncation_of_coupled_bodies_needs_the_group_fallback():
    problem = Quadratic([1.0, 0.02, 1.0])           # body 1 is held back: the truncated step goes uphill
    q = torch.zeros(3, 4, 3, dtype=torch.float64)
    g, d = _newton(problem, q)
    step = problem.truncate(q, d).q - q
    assert float((g * d).sum()) < 0 < float((g * step).sum())

    _, _, _, s, ok = globalized_update(problem, q, g, d)
    assert not ok and s == 0.0                      # without groups: no step size is accepted

    groups = coupled_groups(3, torch.tensor([[0, 1]]))
    q_new, g_new, alpha, s, ok = globalized_update(problem, q, g, d, groups=groups)
    assert ok and problem.value(q_new) < problem.value(q)
    assert alpha.tolist() == [0.02, 0.02, 1.0]      # one fraction for the coupled pair, body 2 untouched
    assert abs(float(q_new[2, 0, 0]) - 1.0) < 1e-12  # the independent body takes its full Newton step


def test_fallback_is_not_used_when_the_plain_step_is_accepted():
    problem = Quadratic([1.0, 1.0, 0.5])
    q = torch.zeros(3, 4, 3, dtype=torch.float64)
    g, d = _newton(problem, q)
    a = globalized_update(problem, q, g, d)
    b = globalized_update(problem, q, g, d, groups=coupled_groups(3, torch.tensor([[0, 1]])))
    assert a[4] and b[4] and torch.equal(a[0], b[0]) and torch.equal(a[2], b[2])
