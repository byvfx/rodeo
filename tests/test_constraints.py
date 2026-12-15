"""Phase 3: anchor constraints (glue, spring): derivative checks, invariances, breaking, and two dynamic checks."""
import math

import numpy as np
import pytest
import torch
import trimesh

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints.anchor import ConstraintSet, coalesce

H = 1 / 120


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return trimesh.transformations.rotation_matrix(angle, axis)[:3, :3]


def random_state(seed=0, bodies=4, spread=0.3):
    """q of near-rigid bodies in general position (rows 1..3 = columns of A)."""
    rng = np.random.default_rng(seed)
    q = np.zeros((bodies, 4, 3))
    q[:, 0] = rng.normal(size=(bodies, 3)) * spread
    for b in range(bodies):
        a = rotation(rng.normal(size=3), rng.uniform(0, 3)) + 0.02 * rng.normal(size=(3, 3))
        q[b, 1:] = a.T
    return torch.tensor(q)


def mixed_set(q, seed=1):
    """Glue, springs with rest length, world anchors, damping and rotation terms, two constraints on one pair."""
    rng = np.random.default_rng(seed)
    a = [0, 1, 2, 3, 0, 2, 1]
    b = [1, 2, 3, -1, 1, 0, -1]
    k = len(a)
    pa = rng.normal(size=(k, 3)) * 0.2
    pb = pa + rng.normal(size=(k, 3)) * 0.1
    pb[[0, 6]] = pa[[0, 6]]                                   # glue: coincident anchors
    cs = ConstraintSet.build(q, a, b, pa, pb, stiffness=rng.uniform(1e2, 1e4, k), damping=rng.uniform(0, 5, k),
                             rot_stiffness=[30.0, 0, 5.0, 12.0, 0, 0, 7.0],
                             rot_damping=[2.0, 0, 1.0, 0.5, 0, 0, 3.0])
    cs.rest_length[[0, 6]] = 0.0
    cs.rest_length[1] *= 1.7                                  # compressed spring: indefinite Hessian
    return cs


def moved(q, seed=5, size=0.05):
    return q + size * torch.tensor(np.random.default_rng(seed).normal(size=tuple(q.shape)), device=q.device)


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


def test_rest_state_has_no_energy_or_force():
    q = random_state()
    cs = mixed_set(q)
    cs.rest_length[1] /= 1.7
    cs.begin_step(q)
    assert float(cs.value(q, H)) == pytest.approx(0.0, abs=1e-18)
    assert float(cs.gradient(q, H).abs().max()) < 1e-9


def test_gradient_matches_finite_differences():
    q0 = random_state()
    cs = mixed_set(q0)
    cs.begin_step(q0)
    q = moved(q0)
    g = cs.gradient(q, H)
    fd = fd_gradient(lambda x: cs.value(x, H), q.clone())
    assert float((g - fd).abs().max()) < 1e-6 * float(g.abs().max())


def test_hessian_matches_finite_differences_of_the_gradient():
    q0 = random_state()
    cs = mixed_set(q0)
    cs.begin_step(q0)
    q = moved(q0)
    h = dense(*cs.hessian(q, H, psd=False))
    eps = 1e-6
    fd = torch.zeros_like(h)
    for i in range(q.numel()):
        e = torch.zeros(q.numel())
        e[i] = eps
        fd[:, i] = ((cs.gradient(q + e.reshape(q.shape), H) - cs.gradient(q - e.reshape(q.shape), H)) / (2 * eps)).reshape(-1)
    assert float((h - h.T).abs().max()) < 1e-9 * float(h.abs().max())
    assert float((h - fd).abs().max()) < 1e-6 * float(h.abs().max())


def test_projected_hessian_is_positive_semidefinite():
    q0 = random_state()
    cs = mixed_set(q0)
    cs.begin_step(q0)
    q = moved(q0)
    raw = torch.linalg.eigvalsh(dense(*cs.hessian(q, H, psd=False)))
    proj = torch.linalg.eigvalsh(dense(*cs.hessian(q, H, psd=True)))
    assert float(raw.min()) < -1.0                           # the compressed spring makes the exact one indefinite
    assert float(proj.min()) > -1e-8 * float(proj.max())


def test_energy_is_invariant_under_a_common_rigid_motion():
    q0 = random_state(bodies=3)
    cs = ConstraintSet.build(q0, [0, 1, 0], [1, 2, 2], np.zeros((3, 3)), np.full((3, 3), 0.1),
                             stiffness=1e3, rot_stiffness=20.0)
    q = moved(q0)
    rot = torch.tensor(rotation([1, 2, 3], 0.8))
    shift = torch.tensor([0.3, -1.0, 2.0])
    q2 = q @ rot.T                                            # x → R x: p and every column of A rotate
    q2[:, 0] += shift
    assert float(cs.value(q2, H)) == pytest.approx(float(cs.value(q, H)), rel=1e-12)
    assert float(cs.value(q, H)) > 1e-3


def test_inactive_constraints_contribute_nothing():
    q0 = random_state()
    cs = mixed_set(q0)
    cs.begin_step(q0)
    q = moved(q0)
    cs.active[:] = False
    assert float(cs.value(q, H)) == 0.0
    assert float(cs.gradient(q, H).abs().max()) == 0.0
    assert float(cs.hessian(q, H)[0].abs().max()) == 0.0


def test_broken_bonds_leave_the_coupling_pairs():
    """A broken bond's Hessian blocks are zero; its body pair must not be listed either, or the solvers'
    group fallback still treats the separated pieces as one."""
    q = random_state()
    cs = ConstraintSet.build(q, [0, 1], [1, 2], q[[1, 2], 0], stiffness=100.0, rot_stiffness=1.0)
    assert cs.hessian(q, H)[1].tolist() == [[0, 1], [1, 2]]
    cs.active[0] = False
    assert cs.hessian(q, H)[1].tolist() == [[1, 2]]


def test_feedback_and_breaking_between_steps():
    q = torch.zeros(2, 4, 3)
    q[:, 1:] = torch.eye(3)
    q[1, 0, 0] = 1.0
    cs = ConstraintSet.build(q, [0, 0], [1, 1], [[0.5, 0, 0]] * 2, stiffness=1000.0, rot_stiffness=10.0,
                             strength=[30.0, 80.0])
    q[1, 0, 0] += 0.05                                        # 5 cm apart: force 50 N
    assert cs.update(q) == 1
    assert cs.active.tolist() == [False, True]
    assert float(cs.feedback["distance"][1]) == pytest.approx(0.05)
    assert float(cs.feedback["force"][1]) == pytest.approx(50.0)
    assert float(cs.feedback["force"][0]) == pytest.approx(50.0)   # measured before it broke
    angle = 0.3                                               # turn body 1 about the anchor: no pull at all
    rot = torch.tensor(rotation([0, 0, 1], angle))
    anchor = torch.tensor([0.5, 0.0, 0.0])
    q[1, 1:] = rot.T
    q[1, 0] = anchor + rot @ torch.tensor([0.5, 0.0, 0.0])    # x = p + A r, r = (−0.5, 0, 0) in body 1
    torque = 2 * 10.0 * math.sin(angle)                       # −∂/∂θ of 2 k_rot (1 − cos θ): 5.91 N·m
    cs.rot_strength[1] = torque * 1.01
    assert cs.update(q) == 0
    assert float(cs.feedback["force"][1]) < 1e-9
    assert float(cs.feedback["torque"][1]) == pytest.approx(torque, rel=1e-9)
    assert float(cs.feedback["angle"][1]) == pytest.approx(angle, rel=1e-9)
    cs.rot_strength[1] = torque * 0.99
    assert cs.update(q) == 1
    assert not cs.active.any()


def test_breaking_torque_is_the_torque_of_the_energy():
    """feedback torque = −dV/dθ of the rotation energy (finite differences), and a stretch alone has none."""
    q = torch.zeros(2, 4, 3)
    q[:, 1:] = torch.eye(3)
    q[1, 0, 0] = 1.0
    cs = ConstraintSet.build(q, [0], [1], [[0.5, 0, 0]], stiffness=0.0, rot_stiffness=7.0)

    def turned(theta):
        out = q.clone()
        out[0, 1:] = torch.tensor(rotation([1, 2, 3], theta)).T
        return out

    for theta in (0.05, 0.4, 1.2):
        cs.update(turned(theta))
        eps = 1e-6
        dv = (cs.value(turned(theta + eps), H) - cs.value(turned(theta - eps), H)) / (2 * eps)
        assert float(cs.feedback["torque"][0]) == pytest.approx(float(dv), rel=1e-6)
    stretched = q.clone()
    stretched[0, 1:] *= 1.01
    cs.update(stretched)
    assert float(cs.feedback["torque"][0]) < 1e-6 and float(cs.feedback["angle"][0]) < 1e-6


# ------------------------------------------------------------------ dynamics (reference solver, GPU)


def _problem(meshes, constraints, **kw):
    from rodeo.solvers.problem import AbdParams, AbdProblem
    bodies, q0 = AffineBodies.from_meshes(meshes, 1000.0, dtype=torch.float64)
    cs = constraints(q0)
    return bodies, q0, cs, AbdProblem(bodies, q0, AbdParams(dt=H, **kw), cs)


def _box(centre, size=0.1):
    m = trimesh.creation.box(extents=[size] * 3)
    return np.asarray(m.vertices) + centre, np.asarray(m.faces)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="contact bridge needs the GPU")
def test_step_gradient_includes_constraints():
    bodies, q0, cs, problem = _problem(
        [_box([0, 1.0, 0]), _box([0.3, 1.0, 0])],
        lambda q: ConstraintSet.build(q, [0, 1], [1, -1], [[0.05, 1, 0], [0.3, 1.2, 0]], [[0.25, 1, 0], [0.3, 1.5, 0]],
                                      stiffness=500.0, damping=2.0, rot_stiffness=3.0))
    problem.begin_step(q0, torch.zeros_like(q0))
    q = moved(q0, size=0.01)
    g = problem.gradient(q)
    fd = fd_gradient(problem.value, q.clone(), eps=1e-6)
    assert float((g - fd).abs().max()) < 1e-5 * float(g.abs().max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="contact bridge needs the GPU")
def test_box_on_a_spring_settles_at_mg_over_k():
    from rodeo.solvers import newton
    from rodeo.solvers.simulate import simulate
    k, rest = 400.0, 0.2
    bodies, q0, cs, problem = _problem(
        [_box([0, 1.0, 0])],
        lambda q: ConstraintSet.build(q, [0], [-1], [[0, 1.0, 0]], [[0, 1.0 + rest, 0]], stiffness=k, damping=8.0))
    out = simulate(problem, q0, 480, newton.solve_step, max_iters=30, rel_tol=1e-9)
    mass = float(bodies.mass[0])
    stretch = float(cs._state(out.q[-1])[0].norm()) - rest
    assert stretch == pytest.approx(mass * 9.81 / k, rel=2e-3)
    assert float((out.q[-1] - out.q[-2]).abs().max()) / H < 1e-3      # at rest


@pytest.mark.skipif(not torch.cuda.is_available(), reason="contact bridge needs the GPU")
def test_undamped_spring_period():
    from rodeo.solvers import newton
    from rodeo.solvers.simulate import simulate
    k, rest = 400.0, 0.2
    bodies, q0, cs, problem = _problem(
        [_box([0, 1.0, 0])],
        lambda q: ConstraintSet.build(q, [0], [-1], [[0, 1.0, 0]], [[0, 1.0 + rest, 0]], stiffness=k))
    # implicit Euler damps the oscillation and lengthens its period: one step turns the phase by atan(ωh)
    out = simulate(problem, q0, 120, newton.solve_step, max_iters=30, rel_tol=1e-10)
    mass = float(bodies.mass[0])
    y = out.q[:, 0, 0, 1].cpu().numpy() - (1.0 - mass * 9.81 / k)       # about the equilibrium height
    up = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
    period = np.diff(up + y[up] / (y[up] - y[up + 1])).mean() * H
    omega = math.sqrt(k / mass)
    assert period == pytest.approx(2 * math.pi * H / math.atan(omega * H), rel=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="contact bridge needs the GPU")
def test_glued_pair_falls_as_one_and_breaks_when_weak():
    from rodeo.solvers import newton
    from rodeo.solvers.simulate import simulate

    def run(strength):
        # body 1 hangs from body 0, which is glued to the world; gap 5 mm between the boxes
        bodies, q0, cs, problem = _problem(
            [_box([0, 1.0, 0]), _box([0.105, 1.0, 0])],
            lambda q: ConstraintSet.build(q, [0, 1], [-1, 0], [[0, 1.0, 0], [0.0525, 1.0, 0]], stiffness=2e5,
                                          rot_stiffness=500.0, strength=[float("inf"), strength]))
        out = simulate(problem, q0, 60, newton.solve_step, max_iters=30, rel_tol=1e-8)
        return q0, out, cs, problem

    q0, out, cs, problem = run(float("inf"))
    assert cs.active.all()
    assert float((out.q[-1] - q0)[:, 0].abs().max()) < 1e-3            # holds: sag below 1 mm
    assert float(cs.feedback["force"][1]) == pytest.approx(9.81, rel=0.05)   # 1 kg hanging

    q0, out, cs, problem = run(5.0)                                          # weaker than the weight
    assert cs.active.tolist() == [True, False]
    assert problem.counters["broken"] == 1
    assert float(q0[1, 0, 1] - out.q[-1, 1, 0, 1]) > 0.5                     # body 1 fell
    assert float((out.q[-1, 0] - q0[0]).abs().max()) < 1e-3                  # body 0 still held


@pytest.mark.skipif(not torch.cuda.is_available(), reason="contact bridge needs the GPU")
def test_newton_inertial_start_gives_the_same_motion():
    """A box on a spring thrown at a second box: started from the inertial move or not, with the trust ball
    following the speed or not, Newton converges to the same steps."""
    from rodeo.solvers import newton
    from rodeo.solvers.simulate import simulate
    ends = []
    from rodeo.contact.nedo_bridge import ContactParams
    iterations = []
    for passes, growth in ((0, 1.0), (8, 1.0), (0, 10.0)):
        bodies, q0, cs, problem = _problem(
            [_box([0, 1.0, 0]), _box([0.25, 1.0, 0])],
            lambda q: ConstraintSet.build(q, [0], [-1], [[0, 1.0, 0]], [[0, 1.3, 0]], stiffness=400.0, damping=2.0),
            contact=ContactParams(stiffness=1.0e6, query_growth=growth))
        v0 = torch.zeros_like(q0)
        v0[0, 0, 0] = 1.5
        out = simulate(problem, q0, 40, newton.solve_step, v0=v0, max_iters=100, rel_tol=1e-9, start_passes=passes)
        assert out.status == "complete" and all(log.status == "converged" for log in out.logs.values())
        ends.append(out.q[-1])
        iterations.append(sum(out.iterations))
    assert float(ends[0][1, 0, 0]) > 0.3                                  # the second box was hit and moved
    # The motion is in the xy plane; a face-on hit amplifies round-off out of the plane (about 1e-2 after 40
    # steps, different with a different trust ball), so the positions are compared in the plane.
    assert max(float((ends[0] - e)[:, 0, :2].abs().max()) for e in ends[1:]) < 1e-6
    assert iterations[2] < iterations[0]                 # 1.5 m/s is 12 mm a step, the base ball 2 mm
    assert problem.bridge.dat.query_radius <= 10 * 0.005 + 1e-12
