"""Phase 3: joints that break, constraints that take their rest shape from the current pose, and switching
from a broken constraint to its successor (`rodeo.constraints.switch`)."""
import math

import numpy as np
import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints import types
from rodeo.constraints.anchor import ConstraintSet
from rodeo.constraints.gear import GearSet
from rodeo.constraints.joint import JointSet, cone_twist, hinge
from rodeo.constraints.switch import Release, Switches
from test_joints import H, INF, _box, gpu, identity_q, moved, one, random_state, rotation, turned


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def rigid(q):
    """q with every body's frame replaced by its nearest rotation."""
    u, _, vt = torch.linalg.svd(q[:, 1:])
    out = q.clone()
    out[:, 1:] = u @ vt
    return out


# ------------------------------------------------------------------ breaking


def test_a_joint_breaks_over_its_force_or_torque_and_not_below():
    q = identity_q(1)
    pulled = q.clone()
    pulled[0, 0, 0] = 0.01                                             # limit force 1e4 · 0.01 = 100 N
    for strength, breaks in ((99.0, True), (101.0, False), (INF, False)):
        js = one(q, cone_twist(0.1, 0.1, 0.1), strength=strength)
        assert js.update(pulled) == int(breaks) and bool(js.active[0]) != breaks
        assert js.update(pulled) == 0                                  # it breaks once
    twisted = turned(q, 0, rotation([1, 0, 0], 0.3))                   # 0.2 rad past the twist limit: 20 N·m
    for strength, breaks in ((19.0, True), (21.0, False)):
        js = one(q, cone_twist(0.1, 0.1, 0.1), rot_strength=strength)
        assert js.update(twisted) == int(breaks)
    inside = one(q, cone_twist(0.5, 0.5, 0.5), rot_strength=1e-6)
    assert inside.update(twisted) == 0                                 # inside its limits a joint carries no load
    broken = one(q, cone_twist(0.1, 0.1, 0.1), strength=99.0)
    broken.update(pulled)
    assert float(broken.value(pulled, H)) == 0.0 and float(broken.feedback["force"][0]) == 100.0
    broken.update(pulled)
    assert float(broken.feedback["force"][0]) == 0.0 and float(broken.feedback["distance"][0]) == 0.0


def test_a_gear_breaks_over_its_torque():
    q = identity_q(2)
    g = GearSet.build(q, [0], [1], [0.0, 0, 1], [0.0, 0, 1], ratio=1.0, stiffness=50.0, strength=4.0)
    g.begin_step(q)
    assert g.update(turned(q, 0, rotation([0, 0, 1], 0.07))) == 0      # 3.5 N·m
    assert g.update(turned(q, 0, rotation([0, 0, 1], -0.09))) == 1 and not bool(g.active[0])


# ------------------------------------------------------------------ rest shape from the current pose


def test_joint_reset_measures_from_the_current_pose():
    q0 = rigid(random_state())
    a, b = [0, 1, 2], [1, -1, 3]
    js = JointSet.build(q0, a, b, np.zeros((3, 3)) + [[0.1, 0.2, 0.3]], twist_axis=[1.0, 0, 0], up_axis=[0, 1.0, 0],
                        lin_stiffness=1e4, ang_stiffness=1e2, motor_stiffness=5.0, **cone_twist(0.2, 0.3, 0.1))
    q = rigid(moved(q0, size=0.2))                                     # rigid: the reset is exact there
    before = [x.clone() for x in js.measure(q)]
    assert float(js.value(q, H)) > 1.0
    js.reset(q, torch.tensor([0, 1]))
    v, sigma, t, m, delta, theta, tau = js.measure(q)[:7]
    eye = torch.eye(3)
    assert float(delta[:2].abs().max()) < 1e-12 and float((m[:2] - eye).abs().max()) < 1e-12
    assert float(theta[:2].abs().max()) < 1e-10 and float(tau[:2].abs().max()) < 1e-12
    assert torch.equal(js.measure(q)[4][2], before[4][2]) and torch.equal(js.measure(q)[3][2], before[3][2])   # untouched
    js.active[2] = False
    assert float(js.value(q, H)) == pytest.approx(0.0, abs=1e-18)       # limits and motor start from here
    # the limits now count from the pose at the reset: 0.25 rad of twist is 0.05 past the 0.2 limit
    frame_x = (q[0, 1:].T @ js.ca[0])[:, 0]
    anchor = torch.einsum("k,kc->c", js.ua[0], q[0])
    twisted = turned(q, 0, rotation(frame_x.numpy(), 0.25), about=tuple(anchor.tolist()))
    assert float(js.measure(twisted)[2][0]) == pytest.approx(0.05, abs=1e-9)


def test_anchor_reset_glue_moves_its_anchor_and_a_spring_takes_its_length():
    q0 = random_state()
    cs = ConstraintSet.build(q0, [0, 1, 2], [1, -1, 3], [[0.1, 0, 0], [0, 0.2, 0], [0, 0, 0.3]],
                             [[0.1, 0, 0], [0, 0.2, 0], [0.4, 0, 0.3]], stiffness=100.0, rot_stiffness=5.0)
    assert cs.rest_length.tolist() == pytest.approx([0.0, 0.0, 0.4])
    q = moved(q0, size=0.2)
    assert float(cs.value(q, H)) > 0.1
    cs.reset(q, torch.arange(3))
    assert float(cs.value(q, H)) == pytest.approx(0.0, abs=1e-20)
    d = cs._state(q)[0].norm(dim=1)
    assert float(d[:2].abs().max()) < 1e-12 and float(cs.rest_length[2]) == pytest.approx(float(d[2])) and float(d[2]) > 0.05
    cs.update(q)
    assert float(cs.feedback["angle"].abs().max()) < 1e-6


# ------------------------------------------------------------------ switching


def _glue_then_cone(q, **cone):
    glue = ConstraintSet.build(q, [0], [-1], [[0.0, 0, 0]], stiffness=1e4, rot_stiffness=50.0, strength=50.0)
    joint = one(q, cone_twist(0.1, 0.1, 0.1), **cone)
    return glue, joint, Switches().link(glue, [0], joint, [0])


def test_a_successor_waits_then_takes_over_at_the_pose_of_the_break():
    q = identity_q(1)
    glue, joint, sw = _glue_then_cone(q)
    assert len(sw) == 1 and not bool(joint.active[0])
    held = turned(q, 0, rotation([0, 0, 1], 0.5))
    held[0, 0, 0] = 0.004                                              # 40 N: the glue holds
    assert float(joint.value(held, H)) == 0.0 and glue.update(held) == 0 and sw.apply(held) == 0
    gone = held.clone()
    gone[0, 0, 0] = 0.006                                              # 60 N
    assert glue.update(gone) == 1 and sw.apply(gone) == 1 and bool(joint.active[0])
    assert float(joint.value(gone, H)) == pytest.approx(0.0, abs=1e-18)  # rest shape = the pose at the break
    assert float(joint.measure(gone)[5][0]) < 1e-9
    further = turned(gone, 0, rotation([0, 0, 1], 0.3), about=(0.006, 0, 0))
    assert float(joint.measure(further)[1][0]) == pytest.approx(0.2, abs=1e-9)   # 0.3 from there, limit 0.1
    assert sw.apply(further) == 0                                      # a link fires once
    joint.active[0] = False
    assert sw.apply(further) == 0


def test_a_release_breaks_glue_at_its_time_and_the_successor_takes_over():
    """`Release`: no force, the glue is switched off at `at` and the cone twist takes over in the same step, once."""
    q = identity_q(1)
    glue, joint, sw = _glue_then_cone(q)
    rel = Release(glue, torch.tensor([0], device=glue.active.device), at=2.5 * H, h=H)
    for _ in range(2):                                                 # steps 1 and 2: before 2.5 h
        assert rel.apply() == 0 and glue.update(q) == 0 and sw.apply(q) == 0
    assert bool(glue.active[0]) and not bool(joint.active[0])
    assert rel.apply() == 1 and not bool(glue.active[0])               # step 3
    assert sw.apply(q) == 1 and bool(joint.active[0])
    assert rel.apply() == 0 and sw.apply(q) == 0                       # once


def test_a_chain_of_successors_moves_one_link_per_step():
    """glue → cone twist → hinge, each with a strength."""
    q = identity_q(1)
    glue, joint, sw = _glue_then_cone(q, rot_strength=5.0)
    last = one(q, hinge())
    sw.link(joint, [0], last, [0])
    apart = q.clone()
    apart[0, 0, 0] = 0.01
    glue.update(apart), joint.update(apart), last.update(apart)
    assert sw.apply(apart) == 1 and bool(joint.active[0]) and not bool(last.active[0])
    bent = turned(apart, 0, rotation([0, 0, 1], 0.3), about=(0.01, 0, 0))        # 0.2 past the limit: 20 N·m
    assert joint.update(bent) == 1 and sw.apply(bent) == 1 and bool(last.active[0])
    assert float(last.measure(bent)[8].abs().max()) < 1e-12
    with pytest.raises(ValueError):
        Switches().link(glue, [0], joint, [0, 0])


@gpu
def test_a_glued_box_that_breaks_off_hangs_on_its_cone_twist_joint():
    """A box glued to the world beside its anchor; the glue is too weak for its weight. Its successor is a
    cone twist joint with a 40° cone: the box swings down to the limit and stays on the anchor."""
    from rodeo.solvers import newton
    from rodeo.solvers.problem import AbdParams, AbdProblem
    from rodeo.solvers.simulate import simulate
    bodies, q0 = AffineBodies.from_meshes([_box([0.2, 1.0, 0])], 1000.0, dtype=torch.float64)
    mass, inertia = types.mass_and_inertia(bodies)
    anchor = [[0.0, 1.0, 0]]
    glue = ConstraintSet.build(q0, [0], [-1], anchor, **types.hard(mass, inertia, [0], [-1], H), rot_strength=1.0)
    lim = cone_twist(0.0, math.radians(40), math.radians(40))
    joint = JointSet.build(q0, [0], [-1], anchor, twist_axis=[1.0, 0, 0], up_axis=[0, 1.0, 0], **lim,
                           **types.joint(mass, inertia, [0], [-1], H, angular_frequency=30.0, angular_damping_ratio=1.0))
    sw = Switches().link(glue, [0], joint, [0])
    problem = AbdProblem(bodies, q0, AbdParams(dt=H), glue, joint, switches=sw)
    out = simulate(problem, q0, 240, newton.solve_step, max_iters=50, rel_tol=1e-10, abs_tol=1e-9)
    assert problem.counters["broken"] == 1 and problem.counters["switched"] == 1
    assert not bool(glue.active[0]) and bool(joint.active[0])
    theta = np.degrees([float(joint.measure(q)[5][0]) for q in out.q])
    assert 40.0 < theta[-1] < 42.0 and abs(theta[-1] - theta[-20]) < 0.1
    joint.update(out.q[-1])
    assert float(joint.feedback["distance"][0]) < 1e-5                 # still on its anchor
