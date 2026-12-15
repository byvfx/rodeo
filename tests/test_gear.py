"""Phase 3, Tier 2: the gear (`rodeo.constraints.gear`): measure, energy, derivatives, dynamics."""
import math

import numpy as np
import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints import types
from rodeo.constraints.gear import GearSet
from rodeo.constraints.joint import JointSet, hinge
from test_joints import H, _box, dense, fd_gradient, gpu, identity_q, moved, random_state, rotation, turned


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def pair(q, ratio=2.0, axis_b=(0.0, 0, 1.0), **kw):
    return GearSet.build(q, [0], [1], [0.0, 0, 1.0], list(axis_b), ratio=ratio, stiffness=50.0, **kw)


def test_mismatch_is_the_turn_about_each_axis_in_ratio():
    q = identity_q(2)
    q[1, 0, 0] = 1.0
    g = pair(q)
    g.begin_step(q)
    a = turned(q, 0, rotation([0, 0, 1], 0.3))
    assert float(g.mismatch(a)[0]) == pytest.approx(0.3, abs=1e-12)
    assert float(g.mismatch(turned(a, 1, rotation([0, 0, 1], -0.15), about=(1.0, 0, 0)))[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(g.mismatch(turned(q, 1, rotation([0, 0, 1], 0.1), about=(1.0, 0, 0)))[0]) == pytest.approx(0.2, abs=1e-12)
    assert float(g.mismatch(turned(q, 0, rotation([1, 0, 0], 0.4)))[0]) == pytest.approx(0.0, abs=1e-12)   # not its axis
    moved_away = q.clone()
    moved_away[0, 0] += torch.tensor([0.3, -0.2, 0.5])
    assert float(g.mismatch(moved_away)[0]) == 0.0                                                      # no position
    assert float(g.value(a, H)) == pytest.approx(0.5 * 50.0 * 0.3 ** 2, rel=1e-12)


def test_axes_turn_with_their_bodies_and_may_differ():
    """Body 1's axis is y; after body 1 is tipped over, its gear axis is the tipped one."""
    q = identity_q(2)
    q = turned(q, 1, rotation([1, 0, 0], 0.7))
    tipped = (rotation([1, 0, 0], 0.7) @ torch.tensor([0.0, 1.0, 0])).numpy()
    g = pair(q, ratio=-3.0, axis_b=tipped)
    g.begin_step(q)
    both = turned(turned(q, 0, rotation([0, 0, 1], 0.6)), 1, rotation(tipped, 0.2))
    assert float(g.mismatch(both)[0]) == pytest.approx(0.6 - 3.0 * 0.2, abs=1e-12)
    with pytest.raises(ValueError):
        GearSet.build(q, [0], [-1], [0.0, 0, 1], [0.0, 0, 1], ratio=1.0, stiffness=1.0)


def test_mismatch_is_carried_between_steps_unless_it_is_a_velocity_gear():
    q = identity_q(2)
    held, loose = pair(q), pair(q, hold=False)
    step1 = turned(q, 0, rotation([0, 0, 1], 0.05))
    step2 = turned(step1, 0, rotation([0, 0, 1], 0.02))
    for g in (held, loose):
        g.begin_step(q)
        g.begin_step(step1)
        g.begin_step(step2)
    assert float(held.error[0]) == pytest.approx(0.07, abs=1e-12) and float(loose.error[0]) == 0.0
    back = turned(step2, 0, rotation([0, 0, 1], -0.07))
    assert float(held.value(back, H)) == pytest.approx(0.0, abs=1e-20)           # undoing the mismatch costs nothing
    assert float(loose.value(back, H)) == pytest.approx(0.5 * 50.0 * 0.07 ** 2, rel=1e-9)
    held.update(step2)
    assert float(held.feedback["error"][0]) == pytest.approx(0.07) and float(held.feedback["torque"][0]) == pytest.approx(3.5)


def _random_gears(q):
    rng = np.random.default_rng(4)
    g = GearSet.build(q, [0, 1, 3, 2], [1, 2, 0, 3], rng.normal(size=(4, 3)), rng.normal(size=(4, 3)),
                      ratio=[2.0, -0.5, 1.0, 3.0], stiffness=rng.uniform(10, 100, 4), hold=[True, True, False, True])
    g.begin_step(moved(q, seed=8, size=0.03))
    g.begin_step(moved(q, seed=9, size=0.03))
    return g


def test_gear_gradient_and_hessian_match_finite_differences():
    q0 = random_state()
    g = _random_gears(q0)
    q = moved(q0, size=0.05)
    assert float(g.error.abs().max()) > 1e-3 and float(g.mismatch(q).abs().min()) > 1e-3
    grad = g.gradient(q, H)
    fd = fd_gradient(lambda x: g.value(x, H), q.clone())
    assert float((grad - fd).abs().max()) < 1e-6 * float(grad.abs().max())
    hm = dense(*g.hessian(q, H, psd=False))
    n, eps = q.numel(), 1e-6
    fdh = torch.zeros(n, n)
    for i in range(n):
        up, dn = q.clone(), q.clone()
        up.reshape(-1)[i] += eps
        dn.reshape(-1)[i] -= eps
        fdh[:, i] = (g.gradient(up, H) - g.gradient(dn, H)).reshape(-1) / (2 * eps)
    assert float((hm - fdh).abs().max()) < 1e-5 * float(hm.abs().max())
    psd = dense(*g.hessian(q, H, psd=True))
    assert float(torch.linalg.eigvalsh(psd).min()) > -1e-8 * float(psd.abs().max())
    assert float(grad[:, 0].abs().max()) == 0.0                                   # a gear applies torque only
    g.active[:] = False
    assert float(g.value(q, H)) == 0.0 and len(g.hessian(q, H)[1]) == 0


@gpu
def test_a_driven_wheel_turns_its_partners_in_ratio_without_drift():
    """Three boxes on hinges: 0 is driven at 3 rad/s about z; 1 (axis z) is geared to it 2:1 and turns the
    other way at half the speed; 2 (axis y) is geared to 1 with ratio −1 across the corner. Run with the
    mismatch carried between steps and as a velocity gear: with a hard gear both keep the angles in ratio here
    (the per-step mismatch is too small to add up to anything in 2 s)."""
    from rodeo.solvers import newton
    from rodeo.solvers.problem import AbdParams, AbdProblem
    from rodeo.solvers.simulate import simulate
    z, y, x = [0.0, 0, 1.0], [0.0, 1.0, 0], [1.0, 0, 0]
    errors = []
    for hold in (True, False):
        bodies, q0 = AffineBodies.from_meshes([_box([0, 1.0, 0]), _box([0.4, 1.0, 0]), _box([0.8, 1.0, 0])], 1000.0,
                                              dtype=torch.float64)
        mass, inertia = types.mass_and_inertia(bodies)
        a, b = [0, 1, 2], [-1, -1, -1]
        js = JointSet.build(q0, a, b, q0[:, 0].cpu().numpy(), twist_axis=[z, z, y], up_axis=[x, x, x], **hinge(),
                            **types.joint(mass, inertia, a, b, H),
                            **{k: np.where(np.arange(3)[:, None] == 0, v, 0.0)
                               for k, v in types.axes(mass, inertia, a, b, H, motors={3: {"velocity": 3.0}}).items()})
        gs = GearSet.build(q0, [0, 1], [1, 2], [z, z], [z, y], ratio=[2.0, -1.0], hold=hold,
                           **types.gear(inertia, [0, 1], [1, 2], H))
        problem = AbdProblem(bodies, q0, AbdParams(dt=H, gravity=9.81), None, js, gears=gs)
        out = simulate(problem, q0, 240, newton.solve_step, max_iters=50, rel_tol=1e-10, abs_tol=1e-9)
        assert out.status == "complete"
        angle = np.unwrap(torch.stack([js.measure(q)[7][:, 0] for q in out.q]).cpu().numpy(), axis=0)
        errors.append(np.abs(angle[:, 0] + 2.0 * angle[:, 1]).max())
        assert angle[-1, 0] == pytest.approx(6.0, abs=0.1)                     # 3 rad/s for 2 s
        assert angle[-1, 1] == pytest.approx(-angle[-1, 0] / 2, abs=2e-3)
        assert angle[-1, 2] == pytest.approx(angle[-1, 1], abs=2e-3)           # ratio −1: the same way about its own axis
    assert max(errors) < 1e-4
