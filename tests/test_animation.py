"""Phase 3: animated bodies (`rodeo.constraints.animation`): they follow keys, push, and keep their velocity
when released."""
import numpy as np
import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints.animation import AnimationSet, rigid_path
from test_joints import H, _box, fd_gradient, gpu, moved, random_state, rotation

CONTACT = dict(radius=0.002, stiffness=1.0e6, friction=0.6, query_radius=0.01)     # as in configs/phase3_*.yaml


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _bodies(n):
    return AffineBodies.from_meshes([_box([0.3 * i, 1.0, 0]) for i in range(n)], 1000.0, device="cpu", dtype=torch.float64)


def test_rigid_path_moves_every_point_of_the_body_rigidly():
    q = random_state(1)[0]
    rot = torch.stack([torch.eye(3), rotation([0, 0, 1], 0.7), rotation([1, 2, 0], -1.1)])
    shift = torch.tensor([[0.0, 0, 0], [0.5, 0, 0], [0, 0.2, -0.3]])
    pivot = torch.tensor([0.3, -0.2, 0.1])
    keys = rigid_path(q, rot, shift, pivot)
    r = torch.tensor([0.4, -0.5, 0.6])                                  # a point in the body's rest frame
    x = q[0] + q[1:].T @ r
    for t in range(3):
        assert torch.allclose(keys[t, 0] + keys[t, 1:].T @ r, rot[t] @ (x - pivot) + pivot + shift[t], atol=1e-12)
    assert torch.allclose(rigid_path(q, rot[:1], shift[:1])[0], q)


def test_energy_gradient_and_hessian_agree():
    bodies, q0 = _bodies(3)
    poses = torch.stack([moved(q0, seed=s, size=0.05)[[0, 2]] for s in (1, 2)])
    an = AnimationSet.build(bodies, [0, 2], poses, weight=torch.tensor([10.0, 3.0]))
    q = moved(q0, seed=9, size=0.02)
    an.begin_step(q)
    g = an.gradient(q, H)
    assert torch.allclose(g, fd_gradient(lambda x: an.value(x, H), q.clone()), rtol=1e-6, atol=1e-4 * float(g.abs().max()))
    assert float(g[1].abs().max()) == 0.0                               # body 1 is not animated
    diag, off_i, off_b = an.hessian(q, H)
    d = moved(torch.zeros_like(q), seed=3, size=1.0)
    lin = torch.einsum("bij,bj->bi", diag, d.reshape(3, 12)).reshape(3, 4, 3)
    assert torch.allclose(an.gradient(q + d, H) - g, lin, rtol=1e-10, atol=1e-6) and len(off_i) == 0 and len(off_b) == 0
    assert float(an.value(torch.cat([poses[0, :1], q[1:2], poses[0, 1:]]), H)) == pytest.approx(0.0, abs=1e-18)


def test_keys_advance_one_per_step_then_hold_and_release_ends_the_pull():
    bodies, q0 = _bodies(2)
    poses = torch.stack([q0[:1] + 0.1 * (t + 1) for t in range(3)])
    an = AnimationSet.build(bodies, [0], poses, release=5)
    seen = []
    for step in range(6):
        an.begin_step(q0)
        seen.append(float(an.target[0, 0, 0] - q0[0, 0, 0]))
        released = an.update(q0, H)
        assert released == int(step == 4)
    assert seen == pytest.approx([0.1, 0.2, 0.3, 0.3, 0.3, 0.3])       # the last key is held
    assert not bool(an.active[0]) and float(an.value(q0, H)) == 0.0 and float(an.gradient(q0, H).abs().max()) == 0.0
    assert float(an.error(q0)[0]) == 0.0
    with pytest.raises(ValueError):
        AnimationSet.build(bodies, [0, 0], poses.repeat(1, 2, 1, 1))
    fixed, qf = AffineBodies.from_meshes([_box([0.0, 1, 0])], 1000.0, static=[True], device="cpu", dtype=torch.float64)
    with pytest.raises(ValueError):
        AnimationSet.build(fixed, [0], qf[None])


def _run(meshes, body, velocity, animated_steps, steps, weight=1.0e4):
    from rodeo.contact.nedo_bridge import ContactParams
    from rodeo.solvers import newton
    from rodeo.solvers.problem import AbdParams, AbdProblem
    from rodeo.solvers.simulate import simulate
    bodies, q0 = AffineBodies.from_meshes(meshes, 1000.0, dtype=torch.float64)
    t = torch.arange(1, animated_steps + 1, dtype=q0.dtype, device=q0.device)[:, None] * H
    shift = t * torch.tensor(velocity, dtype=q0.dtype, device=q0.device)
    eye = torch.eye(3, dtype=q0.dtype, device=q0.device).expand(animated_steps, 3, 3)
    an = AnimationSet.build(bodies, [body], rigid_path(q0[body], eye, shift)[:, None], weight=weight, release=animated_steps)
    problem = AbdProblem(bodies, q0, AbdParams(dt=H, contact=ContactParams(**CONTACT)), animation=an)
    errors = []
    out = simulate(problem, q0, steps, newton.solve_step, max_iters=200, rel_tol=1e-9,
                   on_step=lambda s, q, log: errors.append(float(an.error(q)[0])))
    return problem, an, out.q.cpu().numpy(), errors


@gpu
def test_an_animated_box_follows_its_keys_and_keeps_their_velocity_when_released():
    v = [2.0, 1.0, 0.0]
    problem, an, q, errors = _run([_box([0.0, 1.0, 0])], 0, v, 30, 50)
    assert max(errors) < 2e-5                                           # h² g / w = 7e-8 m once it is up to speed
    assert problem.counters["released"] == 1 and not bool(an.active[0])
    p = q[:, 0, 0]
    assert np.allclose(p[30], [2.0 * 30 * H, 1.0 + 30 * H, 0.0], atol=2e-5)
    after = (p[31:] - p[30:-1]) / H                                     # free flight from the animation's velocity
    n = np.arange(1, len(after) + 1)
    assert np.allclose(after[:, 0], 2.0, atol=1e-3) and np.allclose(after[:, 1], 1.0 - 9.81 * H * n, atol=1e-3)
    assert np.abs(after[:, 2]).max() < 1e-6


@gpu
def test_an_animated_box_pushes_a_free_box_without_passing_through_it():
    """Both boxes 0.1 m, on the ground plane's height; the animated one slides at 0.5 m/s into the other."""
    # offset sideways: with the faces exactly aligned every vertex meets an edge and every edge a parallel edge
    meshes = [_box([0.0, 0.06, 0.03]), _box([0.25, 0.053, 0])]
    problem, an, q, errors = _run(meshes, 0, [0.5, 0.0, 0.0], 120, 120)
    x = q[:, :, 0, 0]
    assert x[-1, 0] == pytest.approx(0.5, abs=2e-3)                     # the pusher stayed on its keys
    assert x[-1, 1] > 0.5 + 0.1                                         # the pushed box is ahead of it
    assert (x[:, 1] - x[:, 0]).min() > 0.1                              # centres never closer than a box width
    assert max(errors) < 2e-3


def test_the_pull_is_capped_at_its_maximum_force():
    bodies, q0 = _bodies(2)
    mass = float(bodies.m4[0, 0, 0])
    an = AnimationSet.build(bodies, [0, 1], q0[None], weight=100.0, max_force=[5.0, float("inf")])
    an.begin_step(q0)
    k = 100.0 * mass / H ** 2                                           # stiffness of the pull for a translation
    for lag in (0.01 * 5.0 / k, 5.0 / k, 3.0 * 5.0 / k, 0.5):
        q = q0.clone()
        q[:, 0, 0] += lag
        g = an.gradient(q, H)
        assert float(g[0, 0, 0]) == pytest.approx(k * lag / (1.0 + (k * lag / 5.0) ** 2) ** 0.5, rel=1e-9)
        assert float(g[0, 0, 0]) < 5.0 and (lag < 0.4 or float(g[0, 0, 0]) > 4.999)     # never above, and it gets there
        assert float(g[1, 0, 0]) == pytest.approx(k * lag, rel=1e-9)   # no limit on body 1
    # derivatives on both sides of the cap, for a general displacement
    for size in (1e-7, 1e-2):
        q = q0 + size * moved(torch.zeros_like(q0), seed=4, size=1.0)
        g = an.gradient(q, H)
        fd = fd_gradient(lambda x: an.value(x, H), q.clone(), eps=1e-3 * size)
        assert torch.allclose(g, fd, rtol=1e-5, atol=1e-6 * float(g.abs().max()))
        diag = an.hessian(q, H)[0]
        d = 1e-4 * size * moved(torch.zeros_like(q0), seed=6, size=1.0)
        lin = torch.einsum("bij,bj->bi", diag, d.reshape(2, 12)).reshape(2, 4, 3)
        assert torch.allclose(an.gradient(q + d, H) - g, lin, rtol=1e-3, atol=1e-6 * float(lin.abs().max()))
        assert float(torch.linalg.eigvalsh(diag).min()) > -1e-9 * float(diag.abs().max())
