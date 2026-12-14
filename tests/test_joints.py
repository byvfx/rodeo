"""Phase 3: cone twist and slider joints (`rodeo.constraints.joint`): measures, derivatives, dynamics."""
import math

import numpy as np
import pytest
import torch
import trimesh

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints import types
from rodeo.constraints.anchor import coalesce
from rodeo.constraints.joint import JointSet, cone_twist, slider

H = 1 / 120
INF = float("inf")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="contact bridge needs the GPU")


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return torch.tensor(trimesh.transformations.rotation_matrix(angle, axis)[:3, :3])


def identity_q(n):
    q = torch.zeros(n, 4, 3)
    q[:, 1:] = torch.eye(3)
    return q


def turned(q, body, rot, about=(0.0, 0.0, 0.0)):
    """q with `body` rotated by `rot` about the world point `about`."""
    q, c = q.clone(), torch.tensor(about)
    a = rot @ q[body, 1:].T
    q[body, 1:] = a.T
    q[body, 0] = c + rot @ (q[body, 0] - c)
    return q


def random_state(n=4, seed=0):
    """Bodies at random places, each a rotation times a small stretch."""
    rng = np.random.default_rng(seed)
    q = torch.zeros(n, 4, 3)
    q[:, 0] = torch.tensor(rng.normal(size=(n, 3)))
    for i in range(n):
        a = rotation(rng.normal(size=3), rng.uniform(0, 2)) @ (torch.eye(3) + 0.05 * torch.tensor(rng.normal(size=(3, 3))))
        q[i, 1:] = a.T
    return q


def mixed_set(q, seed=1):
    """Cone twists and sliders between bodies and to the world; ranges, locks, free axes, damping, motors."""
    rng = np.random.default_rng(seed)
    a = [0, 1, 2, 3, 0, 2, 1]
    b = [1, 2, 3, -1, -1, 0, 3]
    k = len(a)
    limits = [cone_twist(0.2, 0.3, 0.1), cone_twist(0.1, 0.05, 0.4, ((-0.02, 0.03), (0, 0), (-0.01, 0.01))),
              slider((-0.05, 0.1), 0.15), slider((0.0, 0.2), 0.0), cone_twist(INF, 0.25, 0.25),
              cone_twist(0.3, 0.0, 0.3), slider((-0.1, 0.1), INF)]
    stack = lambda key: [x[key] for x in limits]  # noqa: E731
    tw = rng.normal(size=(k, 3))
    return JointSet.build(q, a, b, rng.normal(size=(k, 3)) * 0.3, twist_axis=tw, up_axis=np.cross(tw, rng.normal(size=(k, 3))),
                          lin_lo=stack("lin_lo"), lin_hi=stack("lin_hi"), cone=stack("cone"), twist=stack("twist"),
                          lin_stiffness=rng.uniform(1e2, 1e4, k), ang_stiffness=rng.uniform(1e1, 1e3, k),
                          lin_damping=rng.uniform(0, 5, k), ang_damping=rng.uniform(0, 2, k),
                          motor_stiffness=[0, 40.0, 0, 0, 25.0, 0, 0], motor_damping=[0, 1.0, 0, 0, 0, 2.0, 0],
                          motor_follow=[False, False, False, False, True, False, False])


def moved(q, seed=5, size=0.15):
    return q + size * torch.tensor(np.random.default_rng(seed).normal(size=tuple(q.shape)))


def fd_gradient(f, q, eps=1e-6):
    g = torch.zeros_like(q)
    flat, gf = q.reshape(-1), g.reshape(-1)
    for i in range(flat.numel()):
        old = float(flat[i])
        flat[i] = old + eps
        up = float(f(q))
        flat[i] = old - eps
        dn = float(f(q))
        flat[i] = old
        gf[i] = (up - dn) / (2 * eps)
    return g


def dense(diag, off_i, off_b):
    nb = diag.shape[0]
    off_i, off_b = coalesce(nb, off_i, off_b)
    h = torch.zeros(nb, 12, nb, 12)
    idx = torch.arange(nb)
    h[idx, :, idx, :] = diag
    h[off_i[:, 0], :, off_i[:, 1], :] = off_b
    h[off_i[:, 1], :, off_i[:, 0], :] = off_b.transpose(1, 2)
    return h.reshape(12 * nb, 12 * nb)


def one(q, limits, **kw):
    """A single joint of body 0 to the world at the origin: twist x, up y, out z."""
    kw = {"lin_stiffness": 1e4, "ang_stiffness": 1e2, **kw}
    return JointSet.build(q, [0], [-1], [[0.0, 0, 0]], twist_axis=[1.0, 0, 0], up_axis=[0, 1.0, 0], **limits, **kw)


# ------------------------------------------------------------------ measures


def test_swing_is_limited_by_an_ellipse_and_twist_by_a_range():
    q = identity_q(1)
    js = one(q, cone_twist(0.2, 0.3, 0.1))
    v, sigma, t, _, _, theta, tau = js.measure(turned(q, 0, rotation([0, 0, 1], 0.4)))[:7]      # tilt towards up
    assert float(theta) == pytest.approx(0.4) and float(sigma) == pytest.approx(0.1) and abs(float(t)) < 1e-12
    _, sigma, _, _, _, _, _ = js.measure(turned(q, 0, rotation([0, 1, 0], 0.4)))[:7]            # tilt towards out
    assert float(sigma) == pytest.approx(0.3)
    _, sigma, _, _, _, _, _ = js.measure(turned(q, 0, rotation([0, 1, 0], 0.09)))[:7]           # inside
    assert float(sigma) == 0.0
    for angle in (0.5, -0.5):
        _, sigma, t, _, _, _, tau = js.measure(turned(q, 0, rotation([1, 0, 0], angle)))[:7]
        assert float(tau) == pytest.approx(angle) and float(t) == pytest.approx(math.copysign(0.3, angle))
        assert float(sigma) < 1e-9
    assert float(v.abs().max()) < 1e-12


def test_twist_is_measured_after_the_swing():
    q = identity_q(1)
    js = one(q, cone_twist(INF, INF, INF))
    both = rotation([0, 0, 1], 0.7) @ rotation([1, 0, 0], 0.3)      # twist about the body's own axis, then swing
    _, sigma, t, _, _, theta, tau = js.measure(turned(q, 0, both))[:7]
    assert float(theta) == pytest.approx(0.7) and float(tau) == pytest.approx(0.3)
    assert float(sigma) == 0.0 and float(t) == 0.0


def test_slider_range_and_locks():
    q = identity_q(2)
    q[1, 0] = torch.tensor([1.0, 0, 0])
    js = JointSet.build(q, [0], [1], [[0.5, 0, 0]], twist_axis=[0, 1.0, 0], up_axis=[0, 0, 1.0],
                        **slider((-0.1, 0.2), 0.3), lin_stiffness=1.0, ang_stiffness=1.0)
    p = q.clone()
    p[0, 0] += torch.tensor([0.02, 0.3, 0.0])                        # slid 0.3 along y, 0.02 off the axis
    v, sigma, t, _, delta, _, _ = js.measure(p)[:7]
    assert delta.tolist()[0] == pytest.approx([0.3, 0.0, 0.02]) and v.tolist()[0] == pytest.approx([0.1, 0.0, 0.02])
    p[0, 0] = q[0, 0] + torch.tensor([0.0, -0.05, 0.0])
    assert float(js.measure(p)[0].abs().max()) < 1e-12
    _, sigma, t, _, _, _, _ = js.measure(turned(q, 0, rotation([0, 1, 0], 0.25), about=(0.5, 0, 0)))[:7]
    assert float(sigma) < 1e-9 and float(t) == 0.0                   # turning about the hinge, inside the range
    _, sigma, t, _, _, _, _ = js.measure(turned(q, 0, rotation([1, 0, 0], 0.25), about=(0.5, 0, 0)))[:7]
    assert float(sigma) == pytest.approx(0.25)                       # any other turn is locked


def test_goal_body_carries_the_frame():
    """Moving both bodies together changes nothing; the limits follow body b."""
    q = random_state()
    js = mixed_set(q)
    rot, shift = rotation([1, 2, 3], 0.9), torch.tensor([0.3, -0.2, 0.5])
    p = q.clone()
    p[:, 0] = q[:, 0] @ rot.T + shift
    p[:, 1:] = q[:, 1:] @ rot.T
    two = js.body_b >= 0
    for x, y in zip(js.measure(q), js.measure(p)):
        assert float((x - y)[two].abs().max()) < 1e-10


# ------------------------------------------------------------------ derivatives


def test_inside_the_limits_there_is_no_energy_or_force():
    q = random_state()
    js = mixed_set(q)
    js.begin_step(q)
    assert float(js.value(q, H)) == pytest.approx(0.0, abs=1e-18)
    assert float(js.gradient(q, H).abs().max()) < 1e-9
    diag, _, _ = js.hessian(q, H, psd=False)
    assert torch.isfinite(diag).all()


def test_gradient_matches_finite_differences():
    q0 = random_state()
    js = mixed_set(q0)
    js.begin_step(moved(q0, seed=3, size=0.05))
    q = moved(q0)
    v, sigma, t = js.measure(q)[:3]
    assert int((sigma > 0).sum()) >= 4 and int((t != 0).sum()) >= 3 and int((v.abs() > 0).any(1).sum()) >= 5
    g = js.gradient(q, H)
    fd = fd_gradient(lambda x: js.value(x, H), q.clone())
    assert float((g - fd).abs().max()) < 1e-6 * float(g.abs().max())


def test_hessian_matches_finite_differences_of_the_gradient():
    q0 = random_state()
    js = mixed_set(q0)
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


def test_psd_hessian_is_positive_semidefinite_and_exact_at_rest():
    q0 = random_state()
    js = mixed_set(q0)
    js.begin_step(q0)
    hm = dense(*js.hessian(moved(q0), H, psd=True))
    assert float(torch.linalg.eigvalsh(hm).min()) > -1e-8 * float(hm.abs().max())
    locked = one(identity_q(1), slider((0.0, 0.0), 0.0))             # everything locked: convex at rest
    q = identity_q(1)
    exact, clamped = locked.hessian(q, H, psd=False)[0], locked.hessian(q, H, psd=True)[0]
    assert float((exact - clamped).abs().max()) < 1e-9 * float(exact.abs().max())
    assert int((torch.linalg.eigvalsh(exact[0]) > 1e-6).sum()) == 6  # the six rigid motions are stiff


def test_world_joints_and_inactive_joints_leave_no_pairs_or_forces():
    q0 = random_state()
    js = mixed_set(q0)
    q = moved(q0)
    _, pairs, _ = js.hessian(q, H)
    assert len(pairs) == 5 and bool((pairs[:, 0] < pairs[:, 1]).all())
    js.active[:] = False
    assert float(js.value(q, H)) == 0.0 and float(js.gradient(q, H).abs().max()) == 0.0
    diag, pairs, _ = js.hessian(q, H)
    assert len(pairs) == 0 and float(diag.abs().max()) == 0.0


def test_motor_pulls_towards_its_target_and_follow_resets_it():
    q = identity_q(1)
    target = rotation([0, 0, 1], 0.3)
    js = one(q, cone_twist(INF, INF, INF), motor_stiffness=50.0, motor_target=target)
    there = turned(q, 0, target)
    assert float(js.value(there, H)) == pytest.approx(0.0, abs=1e-18)
    small = turned(q, 0, rotation([0, 0, 1], 0.31))
    assert float(js.value(small, H)) == pytest.approx(0.5 * 50.0 * 0.01 ** 2, rel=1e-3)    # ½ k φ²
    follow = one(q, cone_twist(INF, INF, INF), motor_stiffness=50.0, motor_follow=True)
    follow.begin_step(there)
    assert float(follow.value(there, H)) == pytest.approx(0.0, abs=1e-18)


def test_joint_parameters_hard_and_soft():
    mass, inertia = np.array([2.0, 6.0]), np.array([0.1, 0.3])
    p = types.joint(mass, inertia, [0], [1], H, factor=100.0)
    assert p["lin_stiffness"][0] == pytest.approx(100 * 1.5 / H ** 2) and p["ang_stiffness"][0] == pytest.approx(100 * 0.075 / H ** 2)
    assert p["lin_damping"][0] == 0.0
    w = 2 * math.pi * 5.0
    p = types.joint(mass, inertia, [0], [-1], H, angular_frequency=5.0, angular_damping_ratio=0.5)
    assert p["lin_stiffness"][0] == pytest.approx(1e3 * 2.0 / H ** 2)                      # position stays hard
    assert p["ang_stiffness"][0] == pytest.approx(0.1 * w ** 2) and p["ang_damping"][0] == pytest.approx(0.1 * w)
    m = types.motor(inertia, [1], [-1], frequency=5.0)
    assert m["motor_stiffness"][0] == pytest.approx(0.3 * w ** 2) and m["motor_damping"][0] == pytest.approx(2 * 0.3 * w)


# ------------------------------------------------------------------ dynamics (GPU: the step problem)


def _box(centre, size=0.1):
    m = trimesh.creation.box(extents=[size] * 3)
    return np.asarray(m.vertices) + centre, np.asarray(m.faces)


def _run(meshes, joints, steps, *, v0=None, gravity=9.81):
    from rodeo.solvers import newton
    from rodeo.solvers.problem import AbdParams, AbdProblem
    from rodeo.solvers.simulate import simulate
    bodies, q0 = AffineBodies.from_meshes(meshes, 1000.0, dtype=torch.float64)
    js = joints(bodies, q0)
    problem = AbdProblem(bodies, q0, AbdParams(dt=H, gravity=gravity), None, js)
    out = simulate(problem, q0, steps, newton.solve_step, v0=None if v0 is None else v0(q0), max_iters=50,
                   rel_tol=1e-10, abs_tol=1e-9)
    return js, out


@gpu
def test_cone_holds_a_falling_arm_at_its_up_and_out_limits():
    """Two arms hinged to the world at one end, twist axis along the arm: gravity tilts one towards its up
    axis (limit 30°) and the other towards its out axis (limit 10°)."""
    def build(bodies, q0):
        mass, inertia = types.mass_and_inertia(bodies)
        p = types.joint(mass, inertia, [0, 1], [-1, -1], H, angular_frequency=30.0, angular_damping_ratio=1.0)
        lim = cone_twist(0.0, math.radians(30), math.radians(10))
        return JointSet.build(q0, [0, 1], [-1, -1], [[-0.05, 1.0, 0], [1.95, 1.0, 0]], twist_axis=[1.0, 0, 0],
                              up_axis=[[0, 1.0, 0], [0, 0, 1.0]], lin_lo=lim["lin_lo"], lin_hi=lim["lin_hi"],
                              cone=lim["cone"], twist=lim["twist"], **p)

    js, out = _run([_box([0, 1.0, 0]), _box([2.0, 1.0, 0])], build, 360)
    theta = torch.stack([js.measure(q)[5] for q in out.q]).cpu().numpy() * 180 / math.pi
    assert 30.0 < theta[-1, 0] < 31.5 and 10.0 < theta[-1, 1] < 11.5
    assert abs(theta[-1] - theta[-20]).max() < 0.05                                       # at rest
    js.update(out.q[-1])
    assert float(js.feedback["distance"].max()) < 1e-5                                    # the pin holds


@gpu
def test_twist_stays_in_its_range():
    def build(bodies, q0):
        mass, inertia = types.mass_and_inertia(bodies)
        return JointSet.build(q0, [0], [-1], q0[:, 0].cpu().numpy(), twist_axis=[1.0, 0, 0], up_axis=[0, 1.0, 0],
                              **cone_twist(math.radians(20), 0.0, 0.0), **types.joint(mass, inertia, [0], [-1], H))

    def spin(q0):                                                    # 4 rad/s about x
        v = torch.zeros_like(q0)
        v[0, 1:] = (torch.tensor([[0.0, 0, 0], [0, 0, -4.0], [0, 4.0, 0]], device=q0.device) @ q0[0, 1:].T).T
        return v

    js, out = _run([_box([0, 1.0, 0])], build, 240, v0=spin, gravity=0.0)
    tau = torch.stack([js.measure(q)[6] for q in out.q]).cpu().numpy()[:, 0] * 180 / math.pi
    assert tau.max() < 20.5 and tau.min() > -20.5
    assert tau.max() > 19.9 and abs(tau[-1] - tau[-2]) < 0.01       # a hard limit stops the spin (no bounce)
    assert float(torch.stack([js.measure(q)[5] for q in out.q]).max()) < 1e-4            # no swing


@gpu
def test_slider_drops_to_the_end_of_its_range_and_stays_on_its_axis():
    def build(bodies, q0):
        mass, inertia = types.mass_and_inertia(bodies)
        hard_rail = types.joint(mass, inertia, [0], [-1], H)
        return JointSet.build(q0, [0], [-1], q0[:, 0].cpu().numpy(), twist_axis=[0, -1.0, 0], up_axis=[1.0, 0, 0],
                              **slider((0.0, 0.3), 0.0), **hard_rail)

    def push(q0):
        v = torch.zeros_like(q0)
        v[0, 0, 0] = 1.0                                             # sideways, against the rail
        return v

    js, out = _run([_box([0, 1.0, 0])], build, 240, v0=push)
    p = (out.q[:, 0, 0] - out.q[0, 0, 0]).cpu().numpy()
    assert abs(p[:, 0]).max() < 1e-4 and abs(p[:, 2]).max() < 1e-4   # on the axis
    assert p[:, 1].min() > -0.3005 and p[:, 1].min() < -0.2999       # stops at the end of the range
    turn = torch.stack([torch.stack(js.measure(q)[5:7]).abs().max() for q in out.q])
    assert float(turn.max()) < 1e-4
