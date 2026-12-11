"""Phase 2: rigid coordinates, the body network, its solver wrapper and the training scenes."""
import numpy as np
import pytest
import torch

from rodeo.abd import energy_orth as EO
from rodeo.nn import rigid_basis as RB
from rodeo.nn.body_gnn import BodyGNN, BodyGNNConfig, BodyHistory, SegmentNormalizeBackward, build_graph, segment_rms
from rodeo.scenes import worlds as W

F64 = torch.float64


def random_q(count, seed=0, stretch=0.0):
    g = torch.Generator().manual_seed(seed)
    rot = RB.rodrigues(torch.randn((count, 3), generator=g, dtype=F64))
    if stretch:
        s = stretch * torch.randn((count, 3, 3), generator=g, dtype=F64)
        rot = (torch.eye(3, dtype=F64) + 0.5 * (s + s.transpose(1, 2))) @ rot
    p = torch.randn((count, 1, 3), generator=g, dtype=F64)
    return torch.cat([p, rot.transpose(1, 2)], 1)      # rows 1..3 = columns of A


# ---------------------------------------------------------------- rigid coordinates

def test_rodrigues_is_the_matrix_exponential():
    theta = torch.tensor([[0.3, -1.1, 0.7], [1e-6, 2e-6, -1e-6], [0.0, 0.0, 0.0], [3.0, 0.1, -0.2]], dtype=F64)
    r = RB.rodrigues(theta)
    x, y, z = theta.unbind(1)
    o = torch.zeros_like(x)
    k = torch.stack([o, -z, y, z, o, -x, -y, x, o], 1).reshape(-1, 3, 3)
    assert torch.allclose(r, torch.linalg.matrix_exp(k), atol=1e-13)
    assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3, dtype=F64).expand_as(r), atol=1e-13)


def test_split_gradient_is_dual_to_rigid_update():
    """g · Δq(ε) = ε (force·Δp + torque·θ + stretch:S) + O(ε²)."""
    q = random_q(5, seed=1, stretch=0.01)
    gen = torch.Generator().manual_seed(2)
    g = torch.randn(q.shape, generator=gen, dtype=F64)
    dp, theta = torch.randn((5, 3), generator=gen, dtype=F64), torch.randn((5, 3), generator=gen, dtype=F64)
    s = torch.randn((5, 3, 3), generator=gen, dtype=F64)
    s = 0.5 * (s + s.transpose(1, 2))
    force, torque, stretch = RB.split_gradient(q, g)
    linear = (force * dp).sum() + (torque * theta).sum() + (stretch * s).sum()
    errors = []
    for eps in (1e-3, 1e-4):
        work = (g * RB.rigid_update(q, eps * dp, eps * theta, eps * s)).sum()
        errors.append(abs(float(work / eps - linear)))
    assert errors[1] < 2e-4 * abs(float(linear))
    assert errors[1] < 0.2 * errors[0]          # first order: the error shrinks with ε


def test_rotation_update_leaves_the_stiff_energy_unchanged():
    q = random_q(4, seed=3, stretch=0.02)
    theta = torch.tensor([[2.0, -0.4, 0.9]] * 4, dtype=F64)
    q_new = q + RB.rigid_update(q, torch.zeros((4, 3), dtype=F64), theta)
    kv = torch.full((4,), 1e5, dtype=F64)
    assert abs(float(EO.orth_value(q_new, kv) - EO.orth_value(q, kv))) < 1e-9 * float(EO.orth_value(q, kv))


def test_stretch_step_is_a_newton_step_on_the_orthogonality_energy():
    q = random_q(6, seed=4, stretch=1e-3)
    kv = torch.full((6,), 1e5, dtype=F64)
    before = EO.orth_residual(q)
    for _ in range(2):
        _, _, stretch = RB.split_gradient(q, EO.orth_gradient(q, kv))
        zero = torch.zeros((6, 3), dtype=F64)
        q = q + RB.rigid_update(q, zero, zero, RB.stretch_step(stretch, kv))
    after = EO.orth_residual(q)
    assert float(before.min()) > 1e-4
    assert float(after.max()) < 1e-8


# ---------------------------------------------------------------- network

def randomized(config=BodyGNNConfig(), seed=0):
    torch.manual_seed(seed)
    net = BodyGNN(config).double()
    for head in (net.direction_head, net.scale_head):       # the heads are zero-initialized
        torch.nn.init.normal_(head[-1].weight, std=0.3)
    return net


def scene_inputs(count, pairs, seed):
    gen = torch.Generator().manual_seed(seed)
    centres = torch.randn((count, 3), generator=gen, dtype=F64)
    gradient = torch.randn((count, 6), generator=gen, dtype=F64) * 10 ** float(torch.randn((), generator=gen))
    last = BodyHistory(torch.randn((count, 6), generator=gen, dtype=F64),
                       1e-4 * torch.randn((count, 6), generator=gen, dtype=F64),
                       torch.log(torch.tensor([[2e-4, 5e-5]], dtype=F64)))
    flags = torch.zeros((count, 2), dtype=torch.bool)
    flags[0, 0] = True
    return centres, torch.tensor(pairs, dtype=torch.int64).reshape(-1, 2), gradient, last, flags


def run(net, centres, pairs, gradient, history, flags, active, segment):
    graph = build_graph(pairs, centres)
    features = net.features(gradient, history, active, segment, flags).double()
    return net(features, graph, active, segment, history.log_scale)


def test_untrained_network_proposes_nothing_and_keeps_the_scale():
    net = BodyGNN().double()
    centres, pairs, gradient, history, flags = scene_inputs(4, [[0, 1], [1, 2]], 0)
    active = torch.tensor([True, True, True, False])
    update, log_scale = run(net, centres, pairs, gradient, history, flags, active, torch.zeros(4, dtype=torch.int64))
    assert float(update.detach().abs().max()) == 0.0
    assert torch.allclose(log_scale, history.log_scale, atol=1e-12)


def test_inactive_bodies_get_no_update_and_do_not_set_the_normalization():
    net = randomized()
    centres, pairs, gradient, history, flags = scene_inputs(4, [[0, 1], [1, 2]], 1)
    active = torch.tensor([True, True, True, False])
    segment = torch.zeros(4, dtype=torch.int64)
    update, scale = run(net, centres, pairs, gradient, history, flags, active, segment)
    assert float(update[3].detach().abs().max()) == 0.0 and float(update[:3].detach().abs().max()) > 0.0
    gradient2 = gradient.clone()
    gradient2[3] *= 1e6                       # an inactive body's gradient must not leak into the others
    update2, scale2 = run(net, centres, pairs, gradient2, history, flags, active, segment)
    assert torch.allclose(update, update2, atol=1e-12) and torch.allclose(scale, scale2, atol=1e-12)


@pytest.mark.parametrize("normalization", ["joint", "split"])
def test_packed_worlds_do_not_influence_each_other(normalization):
    net = randomized(BodyGNNConfig(normalization=normalization, depth=3))
    a = scene_inputs(3, [[0, 1], [1, 2]], 2)
    b = scene_inputs(5, [[0, 4], [1, 2], [2, 3]], 3)
    alone = []
    for centres, pairs, gradient, history, flags in (a, b):
        n = len(centres)
        alone.append(run(net, centres, pairs, gradient, history, flags, torch.ones(n, dtype=torch.bool),
                         torch.zeros(n, dtype=torch.int64)))
    history = BodyHistory(torch.cat([a[3].last_gradient, b[3].last_gradient]),
                          torch.cat([a[3].last_update, b[3].last_update]),
                          torch.cat([a[3].log_scale, b[3].log_scale]))
    segment = torch.tensor([0] * 3 + [1] * 5)
    update, scale = run(net, torch.cat([a[0], b[0]]), torch.cat([a[1], b[1] + 3]), torch.cat([a[2], b[2]]),
                        history, torch.cat([a[4], b[4]]), torch.ones(8, dtype=torch.bool), segment)
    assert torch.allclose(update, torch.cat([alone[0][0], alone[1][0]]), atol=1e-12)
    assert torch.allclose(scale, torch.cat([alone[0][1], alone[1][1]]), atol=1e-12)


def test_gradient_scale_does_not_change_the_proposal():
    """Features are normalized per segment, so a world of heavier bodies gets the same proposal."""
    net = randomized()
    centres, pairs, gradient, history, flags = scene_inputs(4, [[0, 1], [1, 2], [2, 3]], 5)
    active, segment = torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.int64)
    update, _ = run(net, centres, pairs, gradient, history, flags, active, segment)
    heavy = BodyHistory(1e3 * history.last_gradient, history.last_update, history.log_scale)
    update2, _ = run(net, centres, pairs, 1e3 * gradient, heavy, flags, active, segment)
    assert torch.allclose(update, update2, rtol=1e-9, atol=1e-18)


def test_segment_rms_and_normalized_backward():
    value = torch.tensor([[3.0, 4.0], [0.0, 0.0], [1e-9, 0.0], [5.0, 12.0]], dtype=F64)
    segment = torch.tensor([0, 0, 1, 1])
    active = torch.tensor([True, True, True, False])
    rms = segment_rms(value, active, segment, 3)
    assert torch.allclose(rms, torch.tensor([2.5, 1e-9 / 2 ** 0.5, 0.0], dtype=F64), rtol=1e-12)

    x = torch.randn((4, 2), dtype=F64, requires_grad=True)
    weight = torch.tensor([[1e6], [1e6], [1e-6], [1e-6]], dtype=F64)
    (SegmentNormalizeBackward.apply(x, segment, 2) * weight * torch.randn((4, 2), dtype=F64)).sum().backward()
    norm = torch.zeros(2, dtype=F64).index_add_(0, segment, x.grad.square().sum(1)).sqrt()
    assert torch.allclose(norm, torch.ones(2, dtype=F64), atol=1e-12)


# ---------------------------------------------------------------- training scenes

def test_random_worlds_are_seeded_closed_and_above_ground():
    for seed in range(12):
        meshes, meta = W.random_world(np.random.default_rng(seed))
        again, _ = W.random_world(np.random.default_rng(seed))
        assert len(meshes) == len(again) and all(np.array_equal(a[0], b[0]) for a, b in zip(meshes, again))
        for v, f in meshes:
            tri = v[f]
            volume = (tri[:, 0] * np.cross(tri[:, 1], tri[:, 2])).sum() / 6
            assert volume > 1e-7, meta
            assert v[:, 1].min() > 0.002, meta          # outside the 2 mm ground contact radius


def test_pack_worlds_keeps_worlds_apart():
    rng = np.random.default_rng(0)
    worlds = [W.random_world(rng) for _ in range(5)]
    meshes, world, metas = W.pack_worlds(worlds, spacing=2.0)
    assert len(meshes) == len(world) == sum(len(m) for m, _ in worlds)
    assert [m["bodies"] for m in metas][0][0] == 0 and metas[-1]["bodies"][1] == len(meshes)
    boxes = []
    for meta in metas:
        pts = np.concatenate([meshes[i][0] for i in range(*meta["bodies"])])[:, [0, 2]]
        boxes.append((pts.min(0), pts.max(0)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            gap = np.maximum(boxes[i][0] - boxes[j][1], boxes[j][0] - boxes[i][1]).max()
            assert gap > 0.5


# ---------------------------------------------------------------- solver wrapper (needs the contact kernels)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="NeDO kernels need CUDA")


def make_problem(meshes, dt=1 / 120):
    from rodeo.abd.bodies import AffineBodies
    from rodeo.contact.nedo_bridge import ContactParams
    from rodeo.solvers.problem import AbdParams, AbdProblem

    bodies, q0 = AffineBodies.from_meshes(meshes, 1000.0, device="cuda", dtype=F64)
    params = AbdParams(dt=dt, contact=ContactParams(stiffness=1e5, query_radius=0.01))
    return AbdProblem(bodies, q0, params), q0


@cuda
def test_isolated_body_is_solved_exactly_without_the_network():
    from rodeo.scenes.primitives import box, random_rotation, transform
    from rodeo.solvers.body_gnn import BodyGNNSolver
    from rodeo.solvers.simulate import simulate

    mesh = transform(box([0.1, 0.06, 0.14], 0.05), random_rotation(np.random.default_rng(0)), [0, 1.0, 0])
    problem, q0 = make_problem([mesh])
    solver = BodyGNNSolver(problem, BodyGNN().cuda())
    v0 = torch.zeros_like(q0)
    omega = torch.tensor([[4.0, -7.0, 3.0]], dtype=F64, device="cuda")
    v0[:, 1:] = torch.cross(omega[:, None].expand(-1, 3, -1), q0[:, 1:], dim=2)
    v0[:, 0, 0] = 0.5
    # The DAT trust ball lets a vertex move 4.25 mm per iteration (0.5 γ × query radius), so a body needs
    # ceil(speed × h / 4.25 mm) iterations per step however exact its update is. The tumbling adds a few more
    # (projected Newton on the quartic orthogonality energy): 12 match the Newton reference to 1e-6.
    steps, h = 20, 1 / 120
    out = simulate(problem, q0, steps, solver.solve_step, v0=v0, max_iters=12)
    # Implicit Euler free fall: y_n = y_0 − g h² n(n+1)/2, x_n = x_0 + v t.
    assert abs(float(out.q[-1, 0, 0, 1] - (q0[0, 0, 1] - 9.81 * h * h * steps * (steps + 1) / 2))) < 1e-9
    assert abs(float(out.q[-1, 0, 0, 0] - (q0[0, 0, 0] + 0.5 * steps * h))) < 1e-9
    assert float(EO.orth_residual(out.q[-1]).max()) < 1e-6
    assert max(out.final_residual) < 1e-5 * problem.force_scale
    spin = out.q[-1, 0, 1:] - out.q[0, 0, 1:]
    assert float(spin.norm()) > 0.5                 # it did rotate


@cuda
def test_structure_separates_contact_isolated_and_islands():
    from rodeo.scenes.primitives import box, transform
    from rodeo.solvers.body_gnn import BodyGNNSolver

    cube = box([0.1] * 3, 0.05)
    meshes = [transform(cube, None, [0, 0.0525, 0]), transform(cube, None, [0, 0.155, 0]),      # a 2-stack
              transform(cube, None, [1.0, 0.0525, 0]),                                          # alone on the ground
              transform(cube, None, [2.0, 0.6, 0])]                                             # in the air
    problem, q0 = make_problem(meshes)
    problem.begin_step(q0, torch.zeros_like(q0))
    world = BodyGNNSolver(problem, BodyGNN().cuda()).structure(q0)
    assert world.active.tolist() == [True, True, True, False]
    assert world.isolated.tolist() == [False, False, False, True]
    assert world.flags[:, 0].tolist() == [True, False, True, False]
    assert world.graph.src.numel() == 4 + 2 and world.segments == 1
    islands = BodyGNNSolver(problem, BodyGNN().cuda(), scale_by="island").structure(q0)
    seg = islands.segment.tolist()
    assert seg[0] == seg[1] != seg[2] and seg[3] == islands.segments - 1 and islands.segments == 3


@cuda
def test_one_training_iteration_gives_finite_weight_gradients():
    from rodeo.solvers.body_gnn import BodyGNNSolver

    meshes, world, _ = W.pack_worlds([W.random_stack(np.random.default_rng(0), 3),
                                      W.random_stack(np.random.default_rng(1), 2)])
    problem, q0 = make_problem(meshes)
    torch.manual_seed(0)
    net = BodyGNN().cuda()
    torch.nn.init.normal_(net.direction_head[-1].weight, std=0.1)
    solver = BodyGNNSolver(problem, net, world=torch.as_tensor(world))
    problem.begin_step(q0, torch.zeros_like(q0))
    q = solver.start_step(q0)
    g = problem.gradient(q)
    proposal = solver.propose(q, g)
    q_new, alpha = problem.apply(q, proposal.dq.detach())
    g_new = problem.gradient(q_new)
    proposal.dq.backward(gradient=g_new)
    solver.accept(proposal, alpha)
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(bool(torch.isfinite(x).all()) for x in grads)
    assert sum(float(x.abs().sum()) for x in grads) > 0
    assert float((solver.last_update.abs().sum(1) > 0).float().mean()) == 1.0
