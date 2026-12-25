"""Globalized update (the per-group fallback when per-body truncation turns a descent step into an ascent)
and the inertial start."""
import torch

from rodeo.contact.truncation import Truncation
from rodeo.solvers.common import coupled_groups, globalized_update, inertial_start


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


class Counting(Quadratic):
    def __init__(self, alpha):
        super().__init__(alpha)
        self.tried = []

    def value(self, q):
        self.tried.append(q.clone())
        return super().value(q)


def test_an_uphill_step_goes_to_the_group_fallback_without_being_tried():
    problem = Counting([1.0, 0.02, 1.0])            # as above: per body, the truncated step goes uphill
    q = torch.zeros(3, 4, 3, dtype=torch.float64)
    g, d = _newton(problem, q)
    groups = coupled_groups(3, torch.tensor([[0, 1]]))
    q_new, _, alpha, s, ok = globalized_update(problem, q, g, d, groups=groups)
    assert ok and s == 1.0 and alpha.tolist() == [0.02, 0.02, 1.0]
    assert len(problem.tried) == 2                  # the start and the accepted state, no backtracking in between
    problem.tried.clear()
    before = globalized_update(problem, q, g, d, groups=groups, strict=False)      # the order before 2026-12-24
    assert torch.equal(before[0], q_new) and len(problem.tried) > 12


def test_an_uphill_step_is_still_tried_when_the_group_fallback_fails():
    problem = Quadratic([1.0, 0.02, 1.0])
    q = torch.zeros(3, 4, 3, dtype=torch.float64)
    g, d = _newton(problem, q)
    per_body = problem.truncate(q, d).q             # uphill at its start, as above, yet the only state of lower energy
    problem.value = lambda z: -1.0 if torch.equal(z, per_body) else float(not torch.equal(z, q))
    out = globalized_update(problem, q, g, d, groups=coupled_groups(3, torch.tensor([[0, 1]])))
    assert out[4] and torch.equal(out[0], per_body)


def test_fallback_is_not_used_when_the_plain_step_is_accepted():
    problem = Quadratic([1.0, 1.0, 0.5])
    q = torch.zeros(3, 4, 3, dtype=torch.float64)
    g, d = _newton(problem, q)
    a = globalized_update(problem, q, g, d)
    b = globalized_update(problem, q, g, d, groups=coupled_groups(3, torch.tensor([[0, 1]])))
    assert a[4] and b[4] and torch.equal(a[0], b[0]) and torch.equal(a[2], b[2])


# ------------------------------------------------------------------ inertial start


class Mover:
    """Stub with an inertial target: every truncated move covers `alpha` of what is asked. The energy is the
    squared distance to `goal` (the inertial target unless told otherwise)."""

    def __init__(self, alpha, target, goal=None):
        self.alpha = torch.tensor(alpha, dtype=torch.float64)
        self.q_tilde = target
        self.goal = target if goal is None else goal
        self.free = torch.ones_like(target)
        self.refreshed = []

    def value(self, q):
        return float(((q - self.goal) ** 2).sum())

    def truncate(self, q, d):
        return Truncation(q + self.alpha[:, None, None] * d, self.alpha, bool((self.alpha < 1).any()))

    def refresh(self, q):
        self.refreshed.append(q.clone())


def _target():
    t = torch.zeros(2, 4, 3, dtype=torch.float64)
    t[0, 0, 0], t[1, 0, 1] = 0.04, -0.08
    return t


def test_inertial_start_reaches_a_free_target_in_one_pass():
    target = _target()
    q, used = inertial_start(Mover([1.0, 1.0], target), torch.zeros_like(target))
    assert used == 1 and torch.equal(q, target)


def test_inertial_start_repeats_truncated_moves():
    target = _target()
    problem = Mover([1.0, 0.5], target)
    q, used = inertial_start(problem, torch.zeros_like(target), passes=3)
    assert used == 3 and len(problem.refreshed) == 3
    assert torch.equal(q[0], target[0])                              # the free body arrived in the first pass
    assert abs(float(q[1, 0, 1]) - (-0.08 * (1 - 0.5 ** 3))) < 1e-15  # the other covers half of the rest each pass


def test_inertial_start_stops_when_blocked_and_respects_fixed_bodies():
    target = _target()
    q0 = torch.zeros_like(target)
    q, used = inertial_start(Mover([0.0, 0.0], target), q0)
    assert used == 1 and torch.equal(q, q0)
    problem = Mover([1.0, 1.0], target)
    problem.free[1] = 0.0
    q, used = inertial_start(problem, q0)
    assert used == 1 and torch.equal(q[0], target[0]) and torch.equal(q[1], q0[1])
    q, used = inertial_start(Mover([1.0, 1.0], q0), q0)              # at rest: nothing to do
    assert used == 0 and q is q0


def test_inertial_start_is_dropped_when_it_raises_the_energy():
    target = _target()
    q0 = torch.zeros_like(target)
    problem = Mover([1.0, 0.5], target, goal=-target)                # the energy grows toward the target
    q, used = inertial_start(problem, q0)
    assert used == 0 and q is q0
    assert torch.equal(problem.refreshed[-1], q0)                    # contacts are detected again at the start


class Hill(Quadratic):
    """E = −½ x² + ¼ x⁴ per body: the Newton step near 0 goes uphill to the maximum, where the residual is 0."""
    conservative = True

    def __init__(self):
        self.alpha = torch.ones(3, dtype=torch.float64)

    def value(self, q):
        x = self._x(q)
        return float((-0.5 * x ** 2 + 0.25 * x ** 4).sum())

    def gradient(self, q):
        g = torch.zeros_like(q)
        g[:, 0, 0] = self._x(q) ** 3 - self._x(q)
        return g


def test_a_step_that_lowers_the_residual_but_raises_the_energy_is_rejected():
    problem = Hill()
    q = torch.zeros(3, 4, 3, dtype=torch.float64)
    q[:, 0, 0] = 0.3
    g = problem.gradient(q)
    uphill = -0.9 * q
    assert problem.residual(problem.gradient(q + uphill)) < 0.2 * problem.residual(g)
    assert problem.value(q + uphill) > problem.value(q)
    assert not globalized_update(problem, q, g, uphill)[4]
    problem.conservative = False                    # no energy to go by: the residual decides
    assert globalized_update(problem, q, g, uphill)[4]


def test_a_step_truncated_to_nothing_is_no_progress():
    problem = Quadratic([0.0, 0.0, 0.0])
    q = torch.zeros(3, 4, 3, dtype=torch.float64)
    g, d = _newton(problem, q)
    assert not globalized_update(problem, q, g, d, groups=coupled_groups(3, torch.tensor([[0, 1]])))[4]
