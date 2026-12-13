"""Phase 3: hard and soft constraints (parameters from mass, rotation damping, plasticity) and their dynamics."""
import math

import numpy as np
import pytest
import torch
import trimesh

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints import types
from rodeo.constraints.anchor import ConstraintSet

H = 1 / 120
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="contact bridge needs the GPU")


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return trimesh.transformations.rotation_matrix(angle, axis)[:3, :3]


def identity_q(n):
    q = torch.zeros(n, 4, 3)
    q[:, 1:] = torch.eye(3)
    return q


def _box(centre, size=0.1):
    m = trimesh.creation.box(extents=[size] * 3)
    return np.asarray(m.vertices) + centre, np.asarray(m.faces)


def _period(y):
    up = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
    return np.diff(up + y[up] / (y[up] - y[up + 1])).mean() * H


# ------------------------------------------------------------------ parameters


def test_reduced_mass_and_kinds():
    mass = np.array([2.0, 6.0, np.inf])
    assert types.reduced(mass, [0, 0, 1], [1, -1, 2]).tolist() == pytest.approx([1.5, 2.0, 6.0])
    with pytest.raises(ValueError):
        types.reduced(mass, [2], [-1])
    inertia = np.array([0.1, 0.3, np.inf])
    p = types.hard(mass, inertia, [0], [1], H, kind="position", factor=100.0)
    assert p["stiffness"][0] == pytest.approx(100.0 * 1.5 / H ** 2) and p["rot_stiffness"][0] == 0.0
    s = types.soft(mass, inertia, [0], [1], frequency=3.0, damping_ratio=0.5, kind="rotation")
    w = 2 * math.pi * 3.0
    assert s["stiffness"][0] == 0.0 and s["damping"][0] == 0.0
    assert 2 * s["rot_stiffness"][0] == pytest.approx(0.075 * w ** 2)       # torsional stiffness J ω²
    assert 2 * s["rot_damping"][0] == pytest.approx(2 * 0.5 * 0.075 * w)    # torsional damping 2 ζ J ω
    with pytest.raises(ValueError):
        types.soft(mass, inertia, [0], [1], frequency=1.0, kind="both")


def test_mean_inertia_of_a_cube():
    bodies, _ = AffineBodies.from_meshes([_box([0, 0, 0], 0.2)], 1000.0, device="cpu", dtype=torch.float64)
    mass, inertia = types.mass_and_inertia(bodies)
    assert mass[0] == pytest.approx(8.0)
    assert inertia[0] == pytest.approx(8.0 * 0.2 ** 2 / 6, rel=1e-9)


# ------------------------------------------------------------------ plasticity (between steps)


def test_position_plasticity_moves_the_anchor_past_the_threshold_only():
    q = identity_q(2)
    q[1, 0, 0] = 1.0
    cs = ConstraintSet.build(q, [0, 0, 0], [1, -1, 1], [[0.5, 0, 0]] * 3, stiffness=100.0, damping=4.0,
                             plastic_threshold=[0.01, 0.01, 0.2], plastic_rate=0.5 / H, plastic_hardening=4.0)
    q[0, 0, 1] += 0.05                                        # anchors 5 cm apart
    cs.update(q, H)
    d = cs._state(q)[0].norm(dim=1)
    assert d[:2].tolist() == pytest.approx([0.03, 0.03])      # moved by half of the 4 cm over the threshold
    assert float(d[2]) == pytest.approx(0.05)                 # under its threshold: unchanged
    assert cs.stiffness.tolist() == pytest.approx([200.0, 200.0, 100.0])     # 4^0.5
    assert cs.damping.tolist() == pytest.approx([4.0 * math.sqrt(2)] * 2 + [4.0])
    for _ in range(60):
        cs.update(q, H)
    assert cs._state(q)[0].norm(dim=1)[:2].tolist() == pytest.approx([0.01, 0.01], rel=1e-6)   # flows to the threshold


def test_rest_length_plasticity_follows_stretch_and_compression():
    q = identity_q(2)
    q[1, 0, 0] = 1.0
    cs = ConstraintSet.build(q, [0, 0], [1, 1], [[0, 0, 0]] * 2, [[1.0, 0, 0]] * 2, stiffness=100.0,
                             plastic_threshold=0.1, plastic_rate=0.25 / H)
    q[1, 0, 0] = 1.5
    cs.update(q, H)
    assert cs.rest_length.tolist() == pytest.approx([1.1, 1.1])
    q[1, 0, 0] = 0.5
    cs.update(q, H)
    assert cs.rest_length.tolist() == pytest.approx([1.1 - 0.25 * 0.5] * 2)


def test_angular_plasticity_turns_the_rest_rotation():
    q = identity_q(2)
    cs = ConstraintSet.build(q, [0, 0], [1, -1], [[0, 0, 0]] * 2, stiffness=0.0, rot_stiffness=10.0, rot_damping=1.0,
                             rot_plastic_threshold=0.1, rot_plastic_rate=0.5 / H, rot_plastic_hardening=0.25)
    q[0, 1:] = torch.tensor(rotation([1, 2, 3], 0.4)).T
    cs.update(q, H)
    cs.update(q)                                              # measure only
    assert cs.feedback["angle"].tolist() == pytest.approx([0.25, 0.25], rel=1e-9)   # 0.4 − 0.5·(0.4 − 0.1)
    assert cs.rot_stiffness.tolist() == pytest.approx([5.0, 5.0])
    assert float((cs.rot_rest.transpose(1, 2) @ cs.rot_rest - torch.eye(3)).abs().max()) < 1e-12
    q[0, 1:] = torch.eye(3)
    cs2 = ConstraintSet.build(q, [0], [-1], [[0, 0, 0]], stiffness=0.0, rot_stiffness=10.0,
                              rot_plastic_threshold=0.5, rot_plastic_rate=0.5 / H)
    q[0, 1:] = torch.tensor(rotation([0, 0, 1], 0.4)).T
    cs2.update(q, H)
    assert float((cs2.rot_rest - torch.eye(3)).abs().max()) == 0.0           # under the threshold


def test_no_plasticity_without_a_threshold():
    q = identity_q(1)
    cs = ConstraintSet.build(q, [0], [-1], [[0, 0, 0]], stiffness=10.0, rot_stiffness=1.0)
    before = (cs.world.clone(), cs.rot_rest.clone())
    q[0, 0, 0] = 0.3
    q[0, 1:] = torch.tensor(rotation([0, 1, 0], 0.7)).T
    cs.update(q, H)
    assert torch.equal(cs.world, before[0]) and torch.equal(cs.rot_rest, before[1])


# ------------------------------------------------------------------ dynamics (reference solver, GPU)


def _run(meshes, constraints, steps, *, q_start=None, density=1000.0, gravity=0.0):
    from rodeo.solvers import newton
    from rodeo.solvers.problem import AbdParams, AbdProblem
    from rodeo.solvers.simulate import simulate
    bodies, q0 = AffineBodies.from_meshes(meshes, density, dtype=torch.float64)
    cs = constraints(bodies, q0)
    problem = AbdProblem(bodies, q0, AbdParams(dt=H, gravity=gravity), cs)
    out = simulate(problem, q0 if q_start is None else q_start(q0), steps, newton.solve_step, max_iters=50, rel_tol=1e-10,
                   abs_tol=1e-9)       # without gravity the relative target alone can be unreachable
    return bodies, cs, out


def _soft(kind, **kw):
    def build(bodies, q0):
        n = bodies.num_bodies
        mass, inertia = types.mass_and_inertia(bodies)
        a, b = list(range(n)), [-1] * n
        p = types.soft(mass, inertia, a, b, kind=kind, **kw)
        return ConstraintSet.build(q0, a, b, q0[:, 0].cpu().numpy(), rest_length=0.0, **p)
    return build


@gpu
def test_soft_frequency_does_not_depend_on_mass():
    f = 2.0

    def shifted(q0):
        q = q0.clone()
        q[:, 0, 0] += 0.05
        return q

    # two boxes of different size and density, each on its own soft constraint at its centre of mass
    bodies, cs, out = _run([_box([0, 1.0, 0], 0.1), _box([1.0, 1.0, 0], 0.2)], _soft("position", frequency=f), 240,
                           q_start=shifted, density=[500.0, 3000.0])
    x = out.q[:, :, 0, 0].cpu().numpy() - np.array([0.0, 1.0])
    expected = 2 * math.pi * H / math.atan(2 * math.pi * f * H)         # implicit Euler: phase atan(ωh) per step
    assert _period(x[:, 0]) == pytest.approx(expected, rel=2e-3)
    assert _period(x[:, 1]) == pytest.approx(expected, rel=2e-3)
    assert float(bodies.mass[1] / bodies.mass[0]) == pytest.approx(48.0)


@gpu
def test_soft_damping_ratio_one_does_not_oscillate():
    def shifted(q0):
        q = q0.clone()
        q[:, 0, 0] += 0.05
        return q

    crossings = {}
    for ratio in (0.2, 1.0):
        _, _, out = _run([_box([0, 1.0, 0])], _soft("position", frequency=2.0, damping_ratio=ratio), 240, q_start=shifted)
        x = out.q[:, 0, 0, 0].cpu().numpy()
        crossings[ratio] = int(((x[:-1] > 0) & (x[1:] <= 0)).sum())
        assert abs(x[-1]) < 5e-3 * 0.05 or ratio < 1.0
    assert crossings[0.2] >= 1 and crossings[1.0] == 0


@gpu
def test_soft_angular_frequency():
    f, angle = 2.0, 0.1

    def turned(q0):
        q = q0.clone()
        q[0, 1:] = torch.tensor(rotation([0, 0, 1], angle), device=q.device).T
        return q

    _, _, out = _run([_box([0, 1.0, 0])], _soft("all", frequency=f), 240, q_start=turned)
    theta = torch.atan2(out.q[:, 0, 1, 1], out.q[:, 0, 1, 0]).cpu().numpy()   # column 0 of A is (cos, sin, 0)
    expected = 2 * math.pi * H / math.atan(2 * math.pi * f * H)
    assert _period(theta) == pytest.approx(expected, rel=1e-2)
    assert float(out.q[:, 0, 0].cpu().sub(torch.tensor([0, 1.0, 0])).abs().max()) < 1e-6      # the centre stays put


@gpu
def test_hard_rods_keep_their_length_while_the_chain_swings():
    from rodeo.scenes import fracture
    meshes, meta = fracture.hard_chain(links=3)
    bodies, cs, out = _run(meshes, lambda b, q: fracture.make_constraints(q, meta, {"hard": {"kind": "position"}}, b, H),
                           120, gravity=9.81)
    worst = max(float((cs._state(q)[0].norm(dim=1) - cs.rest_length).abs().max()) for q in out.q[::4])
    assert worst < 2e-5                                                    # 20 µm on 50 mm rods
    assert float(out.q[0, 2, 0, 1] - out.q[:, 2, 0, 1].min()) > 0.3        # the free end swung down


@gpu
def test_hard_all_holds_a_cantilever():
    def build(bodies, q0):
        mass, inertia = types.mass_and_inertia(bodies)
        a, b = [0, 1], [-1, 0]
        p = types.hard(mass, inertia, a, b, H, kind="all")
        return ConstraintSet.build(q0, a, b, [[-0.05, 1.0, 0], [0.0525, 1.0, 0]], rest_length=0.0, **p)

    bodies, cs, out = _run([_box([0, 1.0, 0]), _box([0.105, 1.0, 0])], build, 120, gravity=9.81)
    q0 = out.q[0]
    assert float((out.q[-1] - q0)[:, 0].abs().max()) < 1e-4               # sag below 0.1 mm
    cs.update(out.q[-1])
    assert float(cs.feedback["angle"].max()) < 2e-3
