"""Phase 3, Tier 2: the six-axis joint and its presets (ball, hinge, fixed, universal, hinge2), axis springs
and velocity motors (`rodeo.constraints.joint`): measures, derivatives, dynamics."""
import math

import numpy as np
import pytest
import torch

from rodeo.constraints import types
from rodeo.constraints.joint import JointSet, ball, cone_twist, fixed, hinge, hinge2, six_dof, universal
from test_joints import (H, INF, _box, _run, dense, fd_gradient, gpu, identity_q, moved, one, random_state, rotation,
                         turned)


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def six_set(q, seed=2):
    """Six-axis joints of every preset between bodies and to the world, one cone twist among them; limits,
    springs, dampers and velocity motors on some axes."""
    rng = np.random.default_rng(seed)
    a = [0, 1, 2, 3, 0, 2, 1]
    b = [1, 2, 3, -1, -1, 0, 3]
    k = len(a)
    nan = [float("nan")] * 3
    lim = [ball(), hinge(-0.2, 0.3), fixed(), universal((-0.1, 0.1), (-0.4, 0.2)), hinge2((-0.3, 0.3), (-0.05, 0.05)),
           six_dof(((-0.02, 0.02), (0, 0), (-INF, INF)), ((-0.1, 0.1), (-0.2, 0.2), (-0.3, 0.3))),
           {**cone_twist(0.2, 0.3, 0.1), "ang_lo": nan, "ang_hi": nan}]
    stack = lambda key: [x[key] for x in lim]  # noqa: E731
    cone = [[INF, INF]] * 6 + [lim[6]["cone"]]
    twist = [INF] * 6 + [lim[6]["twist"]]
    ks, cs, rest, vel = (np.zeros((k, 6)) for _ in range(4))
    ks[0, 3:], rest[0, 3:] = [30.0, 20.0, 10.0], [0.1, -0.2, 0.3]        # ball with angular springs
    cs[1, 3], vel[1, 3] = 4.0, 1.5                                        # hinge motor
    ks[4, 0], cs[4, 0], rest[4, 0], cs[4, 5], vel[4, 5] = 800.0, 3.0, 0.01, 2.0, -6.0   # suspension, driven wheel
    ks[5, 2], cs[5, 2], cs[5, 4] = 500.0, 2.0, 1.0
    ks[6, 1], cs[6, 0] = 300.0, 1.0                                       # linear axes of a cone twist
    tw = rng.normal(size=(k, 3))
    return JointSet.build(q, a, b, rng.normal(size=(k, 3)) * 0.3, twist_axis=tw, up_axis=np.cross(tw, rng.normal(size=(k, 3))),
                          lin_lo=stack("lin_lo"), lin_hi=stack("lin_hi"), ang_lo=stack("ang_lo"), ang_hi=stack("ang_hi"),
                          cone=cone, twist=twist, lin_stiffness=rng.uniform(1e2, 1e4, k),
                          ang_stiffness=rng.uniform(1e1, 1e3, k), lin_damping=rng.uniform(0, 5, k),
                          ang_damping=rng.uniform(0, 2, k), spring_stiffness=ks, spring_damping=cs, spring_rest=rest,
                          target_velocity=vel)


# ------------------------------------------------------------------ measures


def test_angles_are_those_of_rx_ry_rz():
    q = identity_q(1)
    js = one(q, ball())
    for angles in ([0.4, -0.7, 1.1], [-2.5, 1.2, 3.0], [3.0, 0.0, 0.0], [0.0, 0.0, -3.1]):
        r = rotation([1, 0, 0], angles[0]) @ rotation([0, 1, 0], angles[1]) @ rotation([0, 0, 1], angles[2])
        alpha = js.measure(turned(q, 0, r))[7][0]
        assert alpha.tolist() == pytest.approx(angles, abs=1e-12)
    assert bool(js.euler[0]) and not bool(one(q, cone_twist(0.1, 0.1, 0.1)).euler[0])


def test_presets_lock_and_free_the_right_axes():
    q = identity_q(1)

    def excess(limits, axis, angle):
        return one(q, limits).measure(turned(q, 0, rotation(axis, angle)))[8][0].abs()

    assert float(excess(ball(), [1, 2, 3], 1.0).max()) == 0.0
    assert float(excess(hinge(), [1, 0, 0], 2.5).max()) == 0.0                       # free about x, any angle
    assert excess(hinge(), [0, 1, 0], 0.2).tolist() == pytest.approx([0, 0.2, 0], abs=1e-12)
    assert excess(hinge(-0.1, 0.3), [1, 0, 0], 0.5).tolist() == pytest.approx([0.2, 0, 0], abs=1e-12)
    assert excess(hinge(-0.1, 0.3), [1, 0, 0], -0.5).tolist() == pytest.approx([0.4, 0, 0], abs=1e-12)
    assert excess(fixed(), [0, 0, 1], 0.2).tolist() == pytest.approx([0, 0, 0.2], abs=1e-12)
    both = rotation([1, 0, 0], 0.7) @ rotation([0, 0, 1], -0.9)                       # the two universal axes
    assert float(one(q, universal()).measure(turned(q, 0, both))[8].abs().max()) < 1e-12
    assert excess(universal(), [0, 1, 0], 0.2)[1] == pytest.approx(0.2)
    wheel = one(q, hinge2((-0.3, 0.3), (-0.1, 0.1)))
    lifted = turned(q, 0, rotation([0, 0, 1], 2.0))
    lifted[0, 0] = torch.tensor([0.25, 0.0, 0.02])
    v, u = wheel.measure(lifted)[0][0], wheel.measure(lifted)[8][0]
    assert v.tolist() == pytest.approx([0.15, 0, 0.02], abs=1e-12) and float(u.abs().max()) < 1e-12


def test_a_universal_joint_keeps_one_axis_in_each_body():
    """Body 0 on body 1: x is carried by the goal body, z by the constrained body."""
    q = random_state(2)
    js = JointSet.build(q, [0], [1], [[0.1, 0.2, 0.3]], twist_axis=[1.0, 0, 0], up_axis=[0, 1.0, 0],
                        lin_stiffness=1e4, ang_stiffness=1e2, **universal())
    x_goal = (q[1, 1:].T @ js.cb[0])[:, 0]
    z_own = (q[0, 1:].T @ js.ca[0])[:, 2]
    q1 = turned(q, 0, rotation(x_goal.numpy(), 0.6), about=(0.1, 0.2, 0.3))
    q2 = turned(q1, 0, rotation((q1[0, 1:].T @ js.ca[0])[:, 2].numpy(), -0.8), about=(0.1, 0.2, 0.3))
    alpha, u = js.measure(q2)[7][0], js.measure(q2)[8][0]
    assert alpha.tolist() == pytest.approx([0.6, 0.0, -0.8], abs=1e-9) and float(u.abs().max()) < 1e-9
    assert float(js.measure(turned(q, 0, rotation(z_own.numpy(), 0.3), about=(0.1, 0.2, 0.3)))[7][0, 2]) == pytest.approx(0.3)


def test_axis_spring_and_motor_energies():
    q = identity_q(1)
    ks, cs, rest, vel = np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6)
    ks[1], rest[1], ks[3], rest[3] = 200.0, 0.05, 30.0, 3.0
    js = one(q, six_dof(((-INF, INF),) * 3), spring_stiffness=ks, spring_rest=rest)
    there = turned(q, 0, rotation([1, 0, 0], -3.0))                       # 6 rad from the rest angle: 0.283 the short way
    there[0, 0, 1] = 0.08
    wrapped = 2 * math.pi - 6.0
    assert float(js.value(there, H)) == pytest.approx(0.5 * 200.0 * 0.03 ** 2 + 0.5 * 30.0 * wrapped ** 2, rel=1e-12)
    cs[3], vel[3] = 2.0, 1.2                                              # motor about x at 1.2 rad/s
    motor = one(q, hinge(), spring_damping=cs, target_velocity=vel)
    motor.begin_step(q)
    assert float(motor.value(turned(q, 0, rotation([1, 0, 0], 1.2 * H)), H)) == pytest.approx(0.0, abs=1e-20)
    assert float(motor.value(q, H)) == pytest.approx(0.5 * 2.0 / H * (1.2 * H) ** 2, rel=1e-12)
    g = motor.gradient(q, H)                                              # torque c (ω − ω_target) about x, as a force on q
    spin = torch.zeros_like(q)
    spin[0, 1:] = (torch.tensor([[0.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]) @ q[0, 1:].T).T
    assert float((g * spin).sum()) == pytest.approx(-2.0 * 1.2, rel=1e-9)
    with pytest.raises(ValueError):
        one(q, cone_twist(0.1, 0.1, 0.1), spring_stiffness=ks)


def test_axis_parameters():
    mass, inertia = np.array([2.0, np.inf]), np.array([0.1, np.inf])
    p = types.axes(mass, inertia, [0], [1], H, springs={0: {"frequency": 3.0, "damping_ratio": 0.5, "rest": 0.02},
                                                           4: {"stiffness": 7.0, "damping": 0.3}},
                   motors={3: {"velocity": 2.0}, 0: {"velocity": -1.0, "factor": 10.0}})
    w = 2 * math.pi * 3.0
    assert p["spring_stiffness"][0].tolist() == pytest.approx([2.0 * w ** 2, 0, 0, 0, 7.0, 0])
    assert p["spring_damping"][0].tolist() == pytest.approx([2.0 * w + 10.0 * 2.0 / H, 0, 0, 100.0 * 0.1 / H, 0.3, 0])
    assert p["spring_rest"][0, 0] == 0.02 and p["target_velocity"][0].tolist() == [-1.0, 0, 0, 2.0, 0, 0]
    with pytest.raises(ValueError):
        types.axes(mass, inertia, [0], [1], H, springs={0: {"frequency": 3.0, "strength": 1.0}})


# ------------------------------------------------------------------ derivatives


def test_six_axis_gradient_matches_finite_differences():
    q0 = random_state()
    js = six_set(q0)
    js.begin_step(moved(q0, seed=3, size=0.05))
    q = moved(q0)
    v, u = js.measure(q)[0], js.measure(q)[8]
    assert int((u.abs() > 0).any(1).sum()) >= 4 and int((v.abs() > 0).any(1).sum()) >= 5
    g = js.gradient(q, H)
    fd = fd_gradient(lambda x: js.value(x, H), q.clone())
    assert float((g - fd).abs().max()) < 1e-6 * float(g.abs().max())


def test_six_axis_hessian_matches_finite_differences_of_the_gradient():
    q0 = random_state()
    js = six_set(q0)
    js.begin_step(moved(q0, seed=3, size=0.05))
    q = moved(q0)
    hm = dense(*js.hessian(q, H, psd=False))
    n, eps = q.numel(), 1e-6
    fd = torch.zeros(n, n)
    for i in range(n):
        up, dn = q.clone(), q.clone()
        up.reshape(-1)[i] += eps
        dn.reshape(-1)[i] -= eps
        fd[:, i] = (js.gradient(up, H) - js.gradient(dn, H)).reshape(-1) / (2 * eps)
    assert float((hm - fd).abs().max()) < 1e-5 * float(hm.abs().max())
    assert float((hm - hm.T).abs().max()) < 1e-9 * float(hm.abs().max())
    psd = dense(*js.hessian(q, H, psd=True))
    assert float(torch.linalg.eigvalsh(psd).min()) > -1e-8 * float(psd.abs().max())


def test_at_rest_everything_is_finite_and_a_fixed_joint_is_stiff_in_six_directions():
    q = random_state()
    js = six_set(q)
    js.begin_step(q)
    assert torch.isfinite(js.gradient(q, H)).all() and torch.isfinite(js.hessian(q, H, psd=False)[0]).all()
    q1 = identity_q(1)
    locked = one(q1, fixed())
    exact, clamped = locked.hessian(q1, H, psd=False)[0], locked.hessian(q1, H, psd=True)[0]
    assert float((exact - clamped).abs().max()) < 1e-9 * float(exact.abs().max())
    assert int((torch.linalg.eigvalsh(exact[0]) > 1e-6).sum()) == 6


# ------------------------------------------------------------------ dynamics (GPU: the step problem)


def _spin(axis, rate):
    """v0 of body 0 turning about `axis` through its centre at `rate` rad/s."""
    w = torch.tensor(axis, dtype=torch.float64) * rate
    cross = torch.tensor([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])

    def v0(q0):
        v = torch.zeros_like(q0)
        v[0, 1:] = (cross.to(q0.device) @ q0[0, 1:].T).T
        return v
    return v0


def _joint(limits, point, *, twist_axis=(1.0, 0, 0), up_axis=(0, 1.0, 0), springs=None, motors=None, **stiff):
    def build(bodies, q0):
        mass, inertia = types.mass_and_inertia(bodies)
        return JointSet.build(q0, [0], [-1], [point], twist_axis=list(twist_axis), up_axis=list(up_axis), **limits,
                              **types.joint(mass, inertia, [0], [-1], H, **stiff),
                              **types.axes(mass, inertia, [0], [-1], H, springs=springs, motors=motors))
    return build


def _angles(js, out):
    return torch.stack([js.measure(q)[7][0] for q in out.q]).cpu().numpy()


@gpu
def test_hinge_spins_freely_through_full_turns_and_holds_the_other_axes():
    js, out = _run([_box([0, 1.0, 0])], _joint(hinge(), [0, 1.0, 0]), 240, v0=_spin([1.0, 0, 0], 6.0), gravity=0.0)
    a = _angles(js, out)
    turned_by = np.abs(np.unwrap(a[:, 0])[-1])
    # 6 rad/s for 2 s would be 12 rad; implicit Euler slows a spinning affine body. A ball joint at the centre
    # applies no torque: the hinge must not slow the spin more than that.
    free, out_free = _run([_box([0, 1.0, 0])], _joint(ball(), [0, 1.0, 0]), 240, v0=_spin([1.0, 0, 0], 6.0), gravity=0.0)
    assert turned_by > 2 * math.pi and turned_by == pytest.approx(np.abs(np.unwrap(_angles(free, out_free)[:, 0])[-1]), abs=1e-3)
    assert np.abs(a[:, 1:]).max() < 1e-4
    js.update(out.q[-1])
    assert float(js.feedback["distance"][0]) < 1e-6


@gpu
def test_hinge_limit_stops_a_falling_arm():
    """A box on an arm about the z axis through a point beside it: it falls until the hinge reaches −60°."""
    lim = hinge(-math.radians(60), math.radians(10))
    js, out = _run([_box([0.2, 1.0, 0])], _joint(lim, [0, 1.0, 0], twist_axis=(0, 0, 1.0), up_axis=(1.0, 0, 0)), 360)
    a = np.degrees(_angles(js, out))
    assert -61.0 < a[:, 0].min() and -60.5 < a[-1, 0] < -59.9 and abs(a[-1, 0] - a[-20, 0]) < 0.05
    assert np.abs(a[:, 1:]).max() < 0.05


@gpu
def test_velocity_motor_drives_a_hinge_against_gravity():
    """The same arm with a motor at 2 rad/s: it turns at that rate, also while lifting the box."""
    js, out = _run([_box([0.2, 1.0, 0])],
                   _joint(hinge(), [0, 1.0, 0], twist_axis=(0, 0, 1.0), up_axis=(1.0, 0, 0), motors={3: {"velocity": 2.0}}),
                   240)
    a = np.unwrap(_angles(js, out)[:, 0])
    rate = np.diff(a) / H
    assert a[-1] == pytest.approx(4.0, abs=0.05) and np.abs(rate[20:] - 2.0).max() < 0.12      # the load shifts it: finite strength


@gpu
def test_ball_joint_holds_the_anchor_and_lets_the_body_turn():
    js, out = _run([_box([0.2, 1.0, 0])], _joint(ball(), [0, 1.0, 0]), 240, v0=_spin([1.0, 0.3, 0], 3.0))
    dist = torch.stack([js.measure(q)[0][0].norm() for q in out.q])
    assert float(dist.max()) < 2e-5
    a = _angles(js, out)
    assert np.abs(a).max(0).min() > 0.3                                # it turned about all three axes


@gpu
def test_fixed_joint_holds_a_box_beside_its_anchor():
    js, out = _run([_box([0.2, 1.0, 0])], _joint(fixed(), [0, 1.0, 0]), 120)
    assert np.abs(_angles(js, out)).max() < 1e-4
    assert float((out.q[-1, 0, 0] - out.q[0, 0, 0]).abs().max()) < 1e-4


@gpu
def test_universal_joint_passes_no_turn_about_the_locked_axis():
    js, out = _run([_box([0, 1.0, 0])], _joint(universal(), [0, 1.0, 0]), 120, v0=_spin([0, 1.0, 0], 5.0), gravity=0.0)
    a = _angles(js, out)
    assert np.abs(a[:, 1]).max() < 1e-3 and np.abs(np.diff(a, axis=0)).max() / H < 0.05   # y locked: it stays put
    js, out = _run([_box([0, 1.0, 0])], _joint(universal(), [0, 1.0, 0]), 120, v0=_spin([0.6, 0, 0.8], 5.0), gravity=0.0)
    a = _angles(js, out)
    assert np.abs(a[:, 1]).max() < 1e-3 and np.abs(a[:, 0]).max() > 1.0 and np.abs(a[:, 2]).max() > 1.0


@gpu
def test_linear_axis_spring_has_its_frequency():
    """All locked but the vertical axis, which has a 2 Hz spring: the box oscillates about m g / k below the anchor."""
    lim = six_dof(((0, 0), (-INF, INF), (0, 0)), ((0, 0),) * 3)
    js, out = _run([_box([0, 1.0, 0])], _joint(lim, [0, 1.0, 0], springs={1: {"frequency": 2.0}}), 240)
    y = out.q[:, 0, 0, 1].cpu().numpy() - 1.0
    w = 2 * math.pi * 2.0
    sag = 9.81 / w ** 2
    assert -2 * sag < y.min() < -1.8 * sag                                          # implicit Euler damps the swing
    centred = y + sag
    up = np.nonzero((centred[:-1] < 0) & (centred[1:] >= 0))[0]
    period = np.diff(up + centred[up] / (centred[up] - centred[up + 1])).mean() * H
    assert period == pytest.approx(w * H / math.atan(w * H) / 2.0, rel=0.01)       # implicit Euler lengthens it
    assert float(out.q[:, 0, 0, [0, 2]].abs().max()) < 1e-6


@gpu
def test_hinge2_wheel_spins_steers_within_its_limit_and_rides_its_spring():
    """A wheel under the world: suspension along −y (the joint's x axis), axle along z, driven at 8 rad/s,
    thrown into a steering turn that the ±20° limit stops."""
    lim = hinge2((-math.radians(20), math.radians(20)), (-0.2, 0.2))
    build = _joint(lim, [0, 1.0, 0], twist_axis=(0, -1.0, 0), up_axis=(1.0, 0, 0),
                   springs={0: {"frequency": 3.0, "damping_ratio": 0.3}}, motors={5: {"velocity": 8.0}})
    js, out = _run([_box([0, 1.0, 0])], build, 240, v0=_spin([0, 1.0, 0], 3.0))
    a = _angles(js, out)
    assert np.degrees(np.abs(a[:, 0]).max()) < 20.6 and np.degrees(np.abs(a[:, 0]).max()) > 19.5
    assert np.abs(a[:, 1]).max() < 2e-3
    spin = np.diff(np.unwrap(a[:, 2])) / H
    assert np.abs(spin[30:] - 8.0).max() < 0.2
    delta = torch.stack([js.measure(q)[4][0] for q in out.q]).cpu().numpy()
    sag = 9.81 / (2 * math.pi * 3.0) ** 2
    assert delta[-1, 0] == pytest.approx(sag, rel=0.03) and np.abs(delta[:, 1:]).max() < 2e-5
