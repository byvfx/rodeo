"""Phase 3: constraints as input of the body network, and training worlds with glue and springs."""
import numpy as np
import pytest
import torch

from rodeo.nn.body_gnn import BodyGNN, BodyGNNConfig, build_graph
from rodeo.scenes import worlds as W
from rodeo.scenes.fracture import build_constraints, constraint_arrays

F64 = torch.float64
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="NeDO kernels need CUDA")


def test_graph_with_constraints_has_six_edge_channels():
    pairs = torch.tensor([[0, 1], [1, 2]])
    centres = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0]], dtype=F64)
    graph = build_graph(pairs, centres, contact=torch.tensor([True, False]), constraint=torch.tensor([0.0, 0.7], dtype=F64))
    assert graph.attr.shape == (3 + 4, 6)
    assert graph.attr[:3].abs().sum() == 0                                   # self loops carry nothing
    assert graph.attr[3:, 3].tolist() == [1.0, 0.0, 1.0, 0.0]                # in contact
    assert graph.attr[3:, 4].tolist() == [0.0, 1.0, 0.0, 1.0]                # constrained
    assert torch.allclose(graph.attr[3:, 5], torch.tensor([0.0, 0.7, 0.0, 0.7]))
    assert build_graph(pairs, centres).attr.shape == (7, 4)                  # Phases 1–2 unchanged


def test_network_sizes_follow_the_config():
    old, new = BodyGNN(BodyGNNConfig()), BodyGNN(BodyGNNConfig(constraints=True))
    assert old.input_encoder[0].in_features == 20 and new.input_encoder[0].in_features == 21
    assert old.blocks[0].message.in_features == 96 + 4 and new.blocks[0].message.in_features == 96 + 6


def test_constraint_worlds_are_seeded_and_their_anchors_sit_between_the_pieces():
    kinds = set()
    for seed in range(16):
        meshes, meta = W.random_world(np.random.default_rng(seed), constraint_fraction=1.0)
        again, _ = W.random_world(np.random.default_rng(seed), constraint_fraction=1.0)
        assert len(meshes) == len(again) and all(np.array_equal(a[0], b[0]) for a, b in zip(meshes, again))
        kinds.add(meta["kind"])
        assert all(v[:, 1].min() > 0.002 for v, _ in meshes), meta["kind"]
        if "glue" in meta:
            g = meta["glue"]
            for a, b, point in zip(g["a"], g["b"], g["points"]):             # anchor within reach of both pieces
                for body in (a, b):
                    assert np.linalg.norm(meshes[body][0] - point, axis=1).min() < 0.05, meta["kind"]
    assert kinds == {"glued_stand", "glued_drop", "springs"}
    assert W.random_world(np.random.default_rng(0))[1]["kind"] in ("stack", "wall", "hull_pile", "voronoi_pile", "drop")


def packed(seeds, device="cuda", radius=0.002):
    from rodeo.abd.bodies import AffineBodies
    from rodeo.contact.nedo_bridge import ContactParams
    from rodeo.solvers.problem import AbdParams, AbdProblem

    worlds = [W.random_world(np.random.default_rng(s), constraint_fraction=1.0) for s in seeds]
    meshes, world, metas = W.pack_worlds(worlds, spacing=3.0)
    bodies, q0 = AffineBodies.from_meshes(meshes, 1000.0, device=device, dtype=F64)
    arrays = [constraint_arrays(m, m["spec"], first_body=m["bodies"][0], shift=m["shift"]) for m in metas]
    cs = build_constraints(q0, arrays)
    params = AbdParams(dt=1 / 120, contact=ContactParams(radius=radius, stiffness=1e6, query_radius=0.01))
    return AbdProblem(bodies, q0, params, cs), q0, torch.as_tensor(world, device=device), metas, arrays


@cuda
def test_packed_constraints_start_at_rest_and_stay_inside_their_world():
    problem, q0, world, metas, arrays = packed(range(6))
    cs = problem.constraints
    assert len(cs) == sum(len(a["a"]) for a in arrays)
    d = cs._state(q0)[0].norm(dim=1)
    assert float((d - cs.rest_length).abs().max()) < 1e-9                    # packing moved anchors with the bodies
    two = cs.body_b >= 0
    assert bool((world[cs.body_a[two]] == world[cs.body_b[two]]).all())


@cuda
def test_constrained_bodies_are_active_and_joined_into_islands():
    from rodeo.solvers.body_gnn import BodyGNNSolver

    seeds = [s for s in range(40) if W.random_world(np.random.default_rng(s), constraint_fraction=1.0)[1]["kind"] == "springs"][:1]
    problem, q0, world, metas, _ = packed(seeds)
    problem.begin_step(q0, torch.zeros_like(q0))
    net = BodyGNN(BodyGNNConfig(constraints=True)).cuda()
    st = BodyGNNSolver(problem, net, scale_by="island").structure(q0)
    assert bool(st.active.all()) and not bool(st.isolated.any())             # in the air, but none is "isolated"
    assert st.flags.shape[1] == 3 and int((st.flags[:, 2] > 0).sum()) == 4   # three hangers and the chain's head
    assert st.graph.attr.shape[1] == 6
    chain = st.segment[3:]
    assert len(set(chain.tolist())) == 1 and st.segments == 4 + 1            # 3 hangers, 1 chain, 1 spare
    constrained = st.graph.attr[:, 4] > 0
    assert int(constrained.sum()) == 2 * (len(q0) - 4) and bool((st.graph.attr[constrained, 5] > 0).all())
    # the Phase 2 network on the same problem: constraint pairs are plain edges, bodies still active
    old = BodyGNNSolver(problem, BodyGNN().cuda()).structure(q0)
    assert bool(old.active.all()) and old.graph.attr.shape[1] == 4 and old.flags.shape[1] == 2


@cuda
def test_one_training_iteration_with_constraints_gives_finite_weight_gradients():
    from rodeo.solvers.body_gnn import BodyGNNSolver

    problem, q0, world, _, _ = packed(range(4))
    torch.manual_seed(0)
    net = BodyGNN(BodyGNNConfig(depth=2, constraints=True)).cuda()
    torch.nn.init.normal_(net.direction_head[-1].weight, std=0.1)
    solver = BodyGNNSolver(problem, net, world=world, scale_by="island")
    problem.begin_step(q0, torch.zeros_like(q0))
    q = solver.start_step(q0)
    g = problem.gradient(q)
    proposal = solver.propose(q, g)
    q_new, alpha = problem.apply(q, proposal.dq.detach())
    g_new = problem.gradient(q_new)
    proposal.dq.backward(gradient=g_new)
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(bool(torch.isfinite(x).all()) for x in grads)
    assert float(net.blocks[0].message.weight.grad[:, -2:].abs().sum()) > 0   # the constraint channels are used


@cuda
def test_world_batch_restores_broken_constraints_on_reset():
    from rodeo.contact.nedo_bridge import ContactParams
    from rodeo.solvers.problem import AbdParams
    from rodeo.train.body_trainer import Tally, TrainConfig, WorldBatch

    cfg = TrainConfig(worlds=4, constraint_worlds=1.0, spacing=3.0, scale_by="island")
    net = BodyGNN(BodyGNNConfig(constraints=True)).cuda()
    params = AbdParams(dt=1 / 120, contact=ContactParams(stiffness=1e6, query_radius=0.01))
    batch = WorldBatch(net, params, cfg, seed=3)
    assert batch.constraints is not None and len(batch.constraint_world) == len(batch.constraints)
    batch.train_iteration(1, Tally())
    batch.constraints.active[:] = False
    batch.reset_worlds(torch.tensor([True, False, True, False], device="cuda"), 1)
    on = batch.constraints.active
    assert bool(on[(batch.constraint_world == 0) | (batch.constraint_world == 2)].all())
    assert not bool(on[(batch.constraint_world == 1) | (batch.constraint_world == 3)].any())


@cuda
def test_diagonal_blocks_match_the_full_hessian():
    """`AbdProblem.diagonal_blocks` (chunked, no off-diagonal blocks) against `hessian_blocks`. The contact
    radius (6 mm) is wider than the 5 mm gaps between fractured pieces, so the pieces start in contact."""
    from rodeo.contact.nedo_bridge import body_hessian_blocks
    problem, q0, _, _, _ = packed(range(4), radius=0.006)
    problem.begin_step(q0, torch.zeros_like(q0))
    full = problem.hessian_blocks(q0)[0]
    lean = problem.diagonal_blocks(q0)
    assert torch.allclose(lean, full, rtol=1e-10, atol=1e-10 * float(full.abs().max()))
    # the contact part alone, several chunks against the unchunked assembly
    b = problem.bodies
    args = (b, b.positions(q0), problem.x_start, problem.bridge, problem.snapshot, problem.lag)
    ids = problem.bridge.hessian_terms(args[1], problem.x_start, problem.snapshot, problem.lag)[0]
    assert len(ids) > 3 * 64                                                 # contact pairs, more than three chunks
    contact = body_hessian_blocks(*args, dtype=F64)[0]
    chunked = body_hessian_blocks(*args, dtype=F64, diagonal_only=True, chunk=64)[0]
    assert float(contact.abs().max()) > 0
    assert torch.allclose(chunked, contact, rtol=1e-10, atol=1e-10 * float(contact.abs().max()))
