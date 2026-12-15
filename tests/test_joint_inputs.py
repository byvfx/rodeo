"""Phase 3: joints and gears as network input (`BodyGNNSolver.coupled_pairs`, `build_graph`), joint worlds
for training (`worlds.random_jointed`) and joint sets joined into one."""
import numpy as np
import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints import types
from rodeo.constraints.anchor import ConstraintSet
from rodeo.constraints.gear import GearSet
from rodeo.constraints.joint import JointSet, cone_twist
from rodeo.nn.body_gnn import BodyGNN, BodyGNNConfig, build_graph
from rodeo.scenes import fracture, worlds
from rodeo.scenes.primitives import box, transform
from test_joints import gpu, H


def test_channel_counts():
    assert (BodyGNNConfig().node_channels, BodyGNNConfig().edge_channels) == (20, 4)
    c = BodyGNNConfig(constraints=True)
    assert (c.node_channels, c.edge_channels) == (21, 6)
    j = BodyGNNConfig(constraints=True, joints=True)
    assert (j.node_channels, j.edge_channels) == (23, 9)


def test_graph_joint_channels():
    pairs = torch.tensor([[0, 1], [1, 2]])
    centres = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    joint = torch.tensor([[0.0, 0.0], [0.7, 0.2]])
    g = build_graph(pairs, centres, contact=torch.tensor([True, False]), constraint=torch.tensor([0.5, 0.0]), joint=joint)
    assert g.attr.shape == (3 + 4, 9) and float(g.attr[:3].abs().sum()) == 0.0       # self loops carry nothing
    edges = g.attr[3:]
    assert edges[:, 3].tolist() == [1, 0, 1, 0] and edges[:, 4].tolist() == [1, 0, 1, 0]
    assert edges[:, 6].tolist() == [0, 1, 0, 1]
    assert edges[:, 7].tolist() == pytest.approx([0, 0.7, 0, 0.7]) and edges[:, 8].tolist() == pytest.approx([0, 0.2, 0, 0.2])
    old = build_graph(pairs, centres, contact=torch.tensor([True, False]), constraint=torch.tensor([0.5, 0.0]))
    assert torch.equal(old.attr, g.attr[:, :6])


def test_join_keeps_order_and_values():
    torch.set_default_dtype(torch.float64)
    try:
        q = torch.zeros((3, 4, 3))
        q[:, 1:] = torch.eye(3)
        kw = dict(twist_axis=[1.0, 0, 0], up_axis=[0, 1.0, 0], lin_stiffness=1e4, ang_stiffness=1e2)
        one = JointSet.build(q, [0], [1], [[0.1, 0, 0]], **kw, **cone_twist(0.1, 0.2, 0.3))
        two = JointSet.build(q, [1, 2], [-1, 1], np.zeros((2, 3)), **kw, **cone_twist(0.4, 0.5, 0.6), strength=7.0)
        both = JointSet.join([one, None, two])
        assert len(both) == 3 and both.body_a.tolist() == [0, 1, 2] and both.body_b.tolist() == [1, -1, 1]
        assert both.strength.tolist() == [float("inf"), 7.0, 7.0] and both.twist.tolist() == pytest.approx([0.1, 0.4, 0.4])
        moved = q + 0.01 * torch.arange(36.0).reshape(3, 4, 3).sin()
        for s in (one, two, both):
            s.begin_step(q)
        assert float(both.value(moved, H)) == pytest.approx(float(one.value(moved, H)) + float(two.value(moved, H)), rel=1e-12)
        assert JointSet.join([None]) is None
    finally:
        torch.set_default_dtype(torch.float32)


def test_random_jointed_worlds_are_valid_and_cover_the_kinds():
    rng = np.random.default_rng(3)
    kinds = set()
    for _ in range(60):
        meshes, meta = worlds.random_jointed(rng)
        kinds.add(meta["kind"])
        assert meta["count"] == len(meshes) and min(float(v[:, 1].min()) for v, _ in meshes) > 0.005
        for g in meta["joints"]:
            assert len(g["a"]) == len(g["b"]) == len(g["points"]) and max(g["a"]) < len(meshes)
            assert g["kind"] in meta["spec"] or "six_axis" in meta["spec"]
    assert kinds == {"jointed_cone_twist", "jointed_ball", "jointed_hinge", "jointed_fixed", "jointed_slider"}
    assert worlds.random_world(np.random.default_rng(0), joint_fraction=1.0)[1]["kind"].startswith("jointed")
    a = worlds.random_world(np.random.default_rng(5))[1]
    b = worlds.random_world(np.random.default_rng(5), joint_fraction=0.0)[1]
    assert a["kind"] == b["kind"] and a["count"] == b["count"]          # old random stream unchanged


@gpu
def test_coupled_pairs_reports_constraints_joints_and_gears():
    from rodeo.solvers.body_gnn import BodyGNNSolver
    from rodeo.solvers.problem import AbdParams, AbdProblem
    cube = box([0.1] * 3)
    meshes = [transform(cube, None, [i * 0.5, 1.0, 0.0]) for i in range(5)]
    bodies, q0 = AffineBodies.from_meshes(meshes, 1000.0, dtype=torch.float64)
    mass, inertia = types.mass_and_inertia(bodies)
    glue = ConstraintSet.build(q0, [0], [1], [[0.25, 1.0, 0]], stiffness=1e5)
    hard = types.joint(mass, inertia, [2, 3, 4], [1, -1, 3], H)
    joints = JointSet.build(q0, [2, 3, 4], [1, -1, 3], np.array([[0.75, 1, 0], [1.5, 1.2, 0], [1.75, 1, 0]]),
                            twist_axis=[1.0, 0, 0], up_axis=[0, 1.0, 0], **hard, **cone_twist(0.1, 0.1, 0.1))
    joints.active[2] = False
    gears = GearSet.build(q0, [4], [0], [0.0, 0, 1], [0.0, 0, 1], ratio=1.0, **types.gear(inertia, [4], [0], H))
    problem = AbdProblem(bodies, q0, AbdParams(dt=H), glue, joints, gears=gears)
    problem.begin_step(q0, torch.zeros_like(q0))
    network = BodyGNN(BodyGNNConfig(constraints=True, joints=True)).cuda()
    solver = BodyGNNSolver(problem, network, scale_by="island")
    pairs, contact, rel, anchor, jrel, janchor = solver.coupled_pairs(torch.zeros((0, 2), dtype=torch.int64, device="cuda"))
    assert pairs.tolist() == [[0, 1], [0, 4], [1, 2]] and not bool(contact.any())       # the broken joint 3–4 is no edge
    assert float(rel[0]) > 0 and rel[1:].tolist() == [0.0, 0.0] and float(anchor.abs().max()) == 0.0
    assert jrel[0].tolist() == [0.0, 0.0] and float(jrel[1, 0]) == 0.0 and float(jrel[1, 1]) > 0.5     # gear: angular only
    assert float(jrel[2, 0]) > 0.5 and float(jrel[2, 1]) > 0.5
    assert (janchor[3] > 0.5).all() and float(janchor[[0, 1, 2, 4]].abs().max()) == 0.0
    st = solver.structure(q0)
    assert st.graph.attr.shape == (5 + 6, 9) and st.flags.shape == (5, 5)
    assert st.active.tolist() == [True] * 5                       # every body is coupled to something
    assert int(st.segments) == 3 and len(set(st.segment[[0, 1, 2, 4]].tolist())) == 1   # island 0-1-2-4, island 3
    g = problem.gradient(q0)
    proposal = solver.propose(q0, g)
    assert proposal.dq.shape == (5, 4, 3) and bool(torch.isfinite(proposal.dq).all())
