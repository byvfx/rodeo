"""Phase 3: the impact rule of anchor constraints (accumulated contact impulse, half-life, propagation)."""
import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints import types
from rodeo.constraints.anchor import ConstraintSet
from test_joints import H, _box, gpu, identity_q


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def chain(n, **kw):
    """Bodies 0 … n in a row, bond i joins body i to body i + 1."""
    q = identity_q(n + 1)
    q[:, 0, 0] = torch.arange(n + 1) * 0.2
    pts = [[0.1 + 0.2 * i, 0, 0] for i in range(n)]
    return q, ConstraintSet.build(q, list(range(n)), list(range(1, n + 1)), pts, stiffness=1e4, **kw)


def test_impact_halves_over_one_half_life_and_adds_up():
    q, cs = chain(1, half_life=10 * H)
    hit, none = torch.tensor([1.0, 0.0]), torch.zeros(2)
    cs.update(q, H, hit)
    assert float(cs.impact[0]) == pytest.approx(1.0)
    for _ in range(10):
        cs.update(q, H, none)
    assert float(cs.impact[0]) == pytest.approx(0.5)
    cs.update(q, H, hit)
    assert float(cs.impact[0]) == pytest.approx(1.0 + 0.5 * 0.5 ** 0.1)
    assert float(cs.feedback["impact"][0]) == float(cs.impact[0])
    forever, now = chain(1)[1], chain(1, half_life=0.0)[1]
    for _ in range(5):
        forever.update(q, H, hit), now.update(q, H, hit)
    assert float(forever.impact[0]) == pytest.approx(5.0) and float(now.impact[0]) == pytest.approx(1.0)


def test_a_body_shares_its_impulse_among_its_active_constraints():
    q = identity_q(2)
    cs = ConstraintSet.build(q, [0, 0, 0], [-1, -1, 1], [[0.0, 0, 0]] * 3, stiffness=1e4)
    cs.update(q, H, torch.tensor([3.0, 0.5]))
    assert cs.impact.tolist() == pytest.approx([1.0, 1.0, 1.5])         # body 1 has one bond: all of its 0.5
    cs.active[0] = False
    cs.impact[:] = 0.0
    cs.update(q, H, torch.tensor([3.0, 0.0]))
    assert cs.impact.tolist() == pytest.approx([0.0, 1.5, 1.5])


def test_propagation_spreads_one_bond_further_per_iteration():
    hit = torch.tensor([1.0, 0, 0, 0])
    q, cs = chain(3, propagation_rate=0.5, propagation_iterations=1)
    cs.update(q, H, hit)
    assert cs.impact.tolist() == pytest.approx([0.875, 0.125, 0.0])     # worked by hand from the rule
    q, cs = chain(3, propagation_rate=0.5, propagation_iterations=2)
    cs.update(q, H, hit)
    assert float(cs.impact[2]) > 0.0 and float(cs.impact[0]) > float(cs.impact[1]) > float(cs.impact[2])
    q, cs = chain(3, propagation_rate=0.5, propagation_iterations=2)
    cs.active[1] = False                                                # a broken bond passes nothing on
    cs.update(q, H, hit)
    assert float(cs.impact[1]) == 0.0 and float(cs.impact[2]) == 0.0 and float(cs.impact[0]) == pytest.approx(1.0)


def test_a_constraint_breaks_over_its_impact_strength_only():
    q, cs = chain(2, impact_strength=torch.tensor([0.9, 1.1]))
    assert cs.wants_impact and not chain(1)[1].wants_impact
    assert cs.update(q, H) == 0                                         # no impulses given: nothing to break on
    assert cs.update(q, H, torch.tensor([1.0, 0.0, 1.0])) == 1
    assert cs.active.tolist() == [False, True] and float(cs.impact[1]) == pytest.approx(1.0)
    assert cs.update(q, H, torch.tensor([0.0, 0.0, 0.2])) == 1          # 1.0 + 0.2 with no decay
    q, cs = chain(1, impact_strength=5.0)
    cs.update(q, H, torch.tensor([2.0, 2.0]))
    cs.reset(q, torch.tensor([0]))
    assert float(cs.impact[0]) == 0.0


def _drop_on_glued_box(impact_strength, steps=90):
    from rodeo.contact.nedo_bridge import ContactParams
    from rodeo.solvers import newton
    from rodeo.solvers.problem import AbdParams, AbdProblem
    from rodeo.solvers.simulate import simulate
    bodies, q0 = AffineBodies.from_meshes([_box([0.0, 1.0, 0]), _box([0.0, 1.3, 0])], [1000.0, 4000.0], dtype=torch.float64)
    mass, inertia = types.mass_and_inertia(bodies)
    glue = ConstraintSet.build(q0, [0], [-1], [[0.0, 1.0, 0]], **types.hard(mass, inertia, [0], [-1], H),
                               impact_strength=impact_strength, half_life=0.01)
    glue.track_impact = True
    problem = AbdProblem(bodies, q0, AbdParams(dt=H, contact=ContactParams(radius=0.002, stiffness=1.0e6, query_radius=0.01)), glue)
    peak = []
    out = simulate(problem, q0, steps, newton.solve_step, max_iters=100, rel_tol=1e-8,
                   on_step=lambda s, q, log: peak.append(float(glue.impact[0])))
    return glue, out, peak


@gpu
def test_a_falling_box_breaks_glue_on_impact_strength_and_resting_weight_does_not():
    """A box glued to the world in mid-air, a 4 kg box dropped on it from 0.2 m. The glue has no force
    strength, so only the impact rule can break it."""
    glue, out, peak = _drop_on_glued_box(float("inf"))
    assert bool(glue.active[0]) and max(peak[:20]) == 0.0               # nothing touches before the landing
    blow, rest = max(peak), peak[-1]
    assert blow > 2.0 * rest > 0.0                                      # the landing stands out from the weight
    assert rest == pytest.approx(4.0 * 9.81 * H / (1 - 0.5 ** (H / 0.01)), rel=0.2)   # m g h per step, decaying of the box resting on it
    assert abs(float(out.q[-1, 0, 0, 1]) - 1.0) < 1e-3                  # held in place
    glue, out, _ = _drop_on_glued_box(0.5 * (blow + rest))
    assert not bool(glue.active[0]) and float(out.q[-1, 0, 0, 1]) < 0.5  # broke at the landing and fell
    glue, _, _ = _drop_on_glued_box(1.5 * blow)
    assert bool(glue.active[0])
