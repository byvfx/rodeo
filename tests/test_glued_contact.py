"""Glued pieces that their glue keeps apart are not checked for contact with each other (`AbdParams.glued_gap`)."""
import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints.anchor import ConstraintSet
from rodeo.contact.nedo_bridge import ContactParams
from rodeo.solvers import newton
from rodeo.solvers.problem import AbdParams, AbdProblem
from rodeo.solvers.simulate import simulate
from test_joints import H, _box, gpu

GAP = 0.005          # between the facing sides of the two boxes
K = 1.0e7            # bond stiffness [N/m]


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def two_boxes(glued_gap, **bond):
    """Two 0.1 m boxes side by side along x, GAP apart, joined by one bond at the middle of the gap."""
    bodies, q0 = AffineBodies.from_meshes([_box([0.0, 0.0, 0.0]), _box([0.1 + GAP, 0.0, 0.0])], density=1000.0,
                                          device="cuda", dtype=torch.float64)
    kw = dict(stiffness=K, strength=K * 1e-4, rot_stiffness=1.0e3, rot_strength=2.0e3 * 1e-3)   # break at 0.1 mm, 1 mrad
    kw.update(bond)
    cs = ConstraintSet.build(q0, [0], [1], [[0.05 + GAP / 2, 0.0, 0.0]], **kw)
    params = AbdParams(dt=H, gravity=0.0, glued_gap=glued_gap,
                       contact=ContactParams(friction=0.0, query_radius=0.01, ground_y=None))
    return AbdProblem(bodies, q0, params, cs), q0


def pairs_between_the_boxes(problem):
    c, vb = problem.snapshot.contacts, problem.bodies.vertex_body.long()
    fb = vb[problem.bridge.faces_i32[:, 0].long()]
    eb = problem.bridge.edge_body.long()
    vt = vb[c.vertex_ids.long()] != fb[c.face_ids.long()]
    ee = eb[c.edge_a.long()] != eb[c.edge_b.long()]
    return int(vt.sum() + ee.sum())


@gpu
def test_only_bonds_that_break_before_they_close_the_gap_hold():
    assert two_boxes(0.003)[0].holds.tolist() == [True]
    assert two_boxes(0.0)[0].holds is None                                    # off
    assert two_boxes(0.003, strength=float("inf"))[0].holds is None           # unbreakable: may be pressed shut
    assert two_boxes(0.003, strength=K * 0.01)[0].holds is None               # breaks only at 10 mm
    assert two_boxes(0.003, rot_stiffness=0.0)[0].holds is None               # free to turn about the bond
    assert two_boxes(0.003, plastic_threshold=1e-5, plastic_rate=1.0)[0].holds is None
    assert two_boxes(0.003, rest_length=GAP)[0].holds is None                 # a spring, not glue


@gpu
def test_held_pairs_are_left_out_of_the_contacts_until_the_bond_breaks():
    for gap, expect_none in ((0.0, False), (0.003, True)):
        problem, q0 = two_boxes(gap)
        problem.begin_step(q0, torch.zeros_like(q0))
        assert (pairs_between_the_boxes(problem) == 0) == expect_none
    problem.constraints.active[0] = False
    problem.refresh(q0)
    assert pairs_between_the_boxes(problem) > 0


@gpu
def test_two_glued_boxes_moving_together_need_fewer_iterations_and_end_in_the_same_place():
    out = {}
    for gap in (0.0, 0.003):
        problem, q0 = two_boxes(gap)
        v0 = torch.zeros_like(q0)
        v0[:, 0, 0] = 3.0                  # 25 mm a step, towards the other box's side for body 0
        out[gap] = simulate(problem, q0, 3, newton.solve_step, v0=v0, keep_logs_every=0, max_iters=100)
        assert out[gap].unconverged == []
        assert int(problem.constraints.active.sum()) == 1
    assert sum(out[0.003].iterations) < sum(out[0.0].iterations)
    assert torch.allclose(out[0.003].q[-1], out[0.0].q[-1], atol=1e-6)
