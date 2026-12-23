"""Force fields (`rodeo.constraints.field`): a pull toward moving targets, capped, with drag; keyed in time."""
import numpy as np
import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints.field import FieldKey, FieldSet, smoothstep
from rodeo.constraints.field_keys import keys_from, target, targets
from test_joints import H, _box, fd_gradient, gpu, moved

CONTACT = dict(radius=0.002, stiffness=1.0e6, friction=0.6, query_radius=0.01)     # as in configs/phase3_*.yaml


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _bodies(n, static=None):
    return AffineBodies.from_meshes([_box([0.3 * i, 1.0, 0]) for i in range(n)], 1000.0, static=static,
                                    device="cpu", dtype=torch.float64)


def test_energy_gradient_and_hessian_agree():
    bodies, q0 = _bodies(3)
    keys = [dict(start=0.0, target="point", centre=(0.2, 1.5, 0.1), spread=0.3, omega=5.0, max_accel=0.8, drag=3.0)]
    f = FieldSet.build(bodies, q0, keys, H, body=[0, 2])
    f.begin_step(q0)
    q = moved(q0, seed=9, size=0.05)
    g = f.gradient(q, H)
    assert torch.allclose(g, fd_gradient(lambda x: f.value(x, H), q.clone()), rtol=1e-6, atol=1e-5 * float(g.abs().max()))
    assert float(g[1].abs().max()) == 0.0                               # body 1 is not in the field
    diag, off_i, off_b = f.hessian(q, H)
    d = moved(torch.zeros_like(q), seed=3, size=1e-4)
    lin = torch.einsum("bij,bj->bi", diag, d.reshape(3, 12)).reshape(3, 4, 3)
    assert torch.allclose(f.gradient(q + d, H) - g, lin, rtol=1e-3, atol=1e-6 * float(g.abs().max()))
    assert len(off_i) == 0 and len(off_b) == 0
    assert bool((torch.linalg.eigvalsh(diag[[0, 2]]) > 0).all())        # positive definite


def test_the_pull_is_capped_at_the_maximum_acceleration():
    bodies, q0 = _bodies(1)
    m = float(bodies.m4[0, 0, 0])
    f = FieldSet.build(bodies, q0, [dict(start=0.0, target="lift", omega=4.0, max_accel=2.0)], H)
    f.begin_step(q0)
    for lag in (0.001, 2.0 / 16, 1.0, 50.0):                            # s₀ = a / k = 0.125 m
        q = q0.clone()
        q[0, 0, 0] += lag
        pull = float(f.gradient(q, H)[0, 0, 0])
        assert pull == pytest.approx(m * 16 * lag / (1 + (16 * lag / 2.0) ** 2) ** 0.5, rel=1e-9)
        assert pull < m * 2.0 and (lag < 10 or pull > 0.999 * m * 2.0)


def test_keys_set_targets_ramp_in_and_switch_off():
    bodies, q0 = _bodies(4)
    keys = [FieldKey(start=0.5, target="lift", ramp=0.2, omega=3.0, height=2.0, jitter=1.0, offset=(0.1, 0, 0)),
            FieldKey(start=1.0, target="point", ramp=0.4, omega=5.0, centre=(1.0, 4.0, 0.0), spread=0.25, drag=2.0),
            FieldKey(start=2.0, target="off", drag=0.5)]
    f = FieldSet.build(bodies, q0, keys, H, seed=3)
    lift, point = f.targets[0], f.targets[1]
    rise = lift[:, 1] - q0[:, 0, 1]
    assert bool(((rise >= 2.0) & (rise < 3.0)).all()) and float(rise.std()) > 0     # each its own height
    assert torch.allclose(lift[:, [0, 2]] - q0[:, 0, [0, 2]], torch.tensor([0.1, 0.0]).expand(4, 2))
    assert float((point - torch.tensor([1.0, 4.0, 0.0])).norm(dim=1).max()) <= 0.25
    c, k, a, g = f.at(0.2)
    assert float(k.max()) == 0.0 and float(g.max()) == 0.0              # before the first key: nothing
    c, k, a, g = f.at(0.6)
    assert torch.allclose(c, lift) and float(k[0]) == pytest.approx(9.0 * smoothstep(0.5))    # coming on: own target
    c, k, a, g = f.at(1.2)
    assert torch.allclose(c, 0.5 * lift + 0.5 * point) and float(k[0]) == pytest.approx(0.5 * 9 + 0.5 * 25)
    assert float(g[0]) == pytest.approx(1.0)
    c, k, a, g = f.at(2.5)
    assert float(k.max()) == 0.0 and float(g[0]) == 0.5                 # off, with the off key's drag
    q = moved(q0, seed=1, size=0.1)
    f.step = int(2.5 / H)
    f.begin_step(q)
    assert float(f.gradient(q, H).abs().max()) == 0.0                   # off: no pull, and no drag at rest
    with pytest.raises(ValueError):
        FieldKey(start=0.0, target="spin")
    assert FieldKey(start="1e-1", max_accel="1e3").max_accel == 1000.0     # YAML's strings for 1e3
    assert FieldKey(start=0.0, target=False).target == "off"              # YAML's bare off


def test_scale_and_wrap_targets():
    """scale: starts scaled about the centre; a wrap lays a cut part's pieces along its circle a segment apart, in the
    order of their numbers, whatever order they come in."""
    starts = np.array([[0.0, 0, 0], [0.5, 0, 0], [1.0, 0, 0], [1.5, 0, 0], [4.0, 2.0, 0]])
    names = ["Bar_s0", "Bar_s1", "Bar_s2", "Bar_s3", "Box"]
    keys = keys_from([{"start": 0, "target": "scale", "centre": [1, 1, 0], "scale": [0.5, 0.25, 1]},
                      {"start": 1, "target": "point", "centre": [0, 3, 0], "spread": 0.5,
                       "wraps": [{"part": "Bar", "axis": [0, 1, 0], "radius": 0.5, "angle": 30}]}])
    squeezed, wrapped = targets(keys, names, starts, group=r"_s\d+")
    np.testing.assert_allclose(squeezed[4], [2.5, 1.25, 0.0])
    ring = wrapped[:4]
    np.testing.assert_allclose(ring[:, 1], 3.0)                                       # in the plane round y
    np.testing.assert_allclose(np.linalg.norm(ring - [0, 3, 0], axis=1), 0.5)
    angles = np.unwrap(np.arctan2(*(ring - [0, 3, 0])[:, [0, 2]].T[::-1]))
    np.testing.assert_allclose(np.abs(np.diff(angles)), 1.0)                          # 0.5 m apart on r = 0.5
    shuffled = targets(keys, names[::-1], starts[::-1], group=r"_s\d+")[1]
    np.testing.assert_allclose(shuffled[::-1][:4], ring)
    assert np.linalg.norm(wrapped[4] - [0, 3, 0]) <= 0.5                               # not wrapped: in the ball
    # a bar that lies the other way round gets the same places, last segment first: it runs round the way it lies
    backwards = targets(keys, names, np.vstack([starts[3::-1], starts[4:]]), group=r"_s\d+")[1]
    np.testing.assert_allclose(backwards[:4], ring[::-1], atol=1e-12)
    assert (ring[-1] - ring[0]) @ (starts[3] - starts[0]) > 0


def test_a_twist_wrings_the_scale_target_more_the_higher_it_is():
    key = FieldKey(start=0.0, target="scale", scale=1.0, centre=(0.0, 0.0, 0.0), twist=45.0)
    for h in (0.0, 1.0, 2.0):           # a point 1 m out along x at height h: turned 45° per metre about y
        out = target(key, 0, "a", (1.0, h, 0.0))
        a = np.radians(45.0 * h)
        np.testing.assert_allclose(out, [np.cos(a), h, -np.sin(a)], atol=1e-12)
    squeezed = target(FieldKey(start=0.0, target="scale", scale=0.5, twist=90.0), 0, "a", (2.0, 1.0, 0.0))
    np.testing.assert_allclose(squeezed, [0.0, 0.5, -1.0], atol=1e-12)   # scaled first, then turned 90°
    with pytest.raises(ValueError):
        FieldKey(start=0.0, target="point", twist=10.0)
    # a turn leans the whole about the edge through the centre: a 2 m post turned 30° about x tips towards +z
    lean = FieldKey(start=0.0, target="scale", scale=1.0, centre=(0.0, 0.0, 0.0), turn=30.0)
    np.testing.assert_allclose(target(lean, 0, "a", (0.0, 2.0, 0.0)), [0.0, 2 * np.cos(np.pi / 6), 1.0], atol=1e-12)
    np.testing.assert_allclose(target(lean, 0, "a", (0.0, 0.0, 0.0)), 0.0, atol=1e-12)   # the edge stays


def test_cut_parts_share_targets():
    """Segments of one cut part get the same random numbers: they lift by the same amount and go to one point."""
    from rodeo.constraints.field_keys import seed_names
    names = ["Ledger_012_s0", "Ledger_012_s1", "Ledger_013_s0", "Plank_001"]
    seeded = seed_names(names, r"_s\d+")
    assert seeded == ["Ledger_012", "Ledger_012", "Ledger_013", "Plank_001"]
    assert seed_names(names) == names
    keys = keys_from([{"start": 0, "target": "lift", "height": 1, "jitter": 2, "scatter": 1},
                      {"start": 1, "target": "point", "centre": [0, 5, 0], "spread": 1}])
    starts = np.array([[0, 1, 0], [1, 1, 0], [0, 2, 0], [3, 1, 0]], float)
    lift, point = targets(keys, names, starts, group=r"_s\d+")
    np.testing.assert_allclose(lift[1] - lift[0], starts[1] - starts[0])       # moved as one
    np.testing.assert_allclose(point[0], point[1])                            # pulled to one point
    assert not np.allclose(point[0], point[2])
    fixed, qf = _bodies(2, static=[True, False])
    with pytest.raises(ValueError):
        FieldSet.build(fixed, qf, keys, H, body=[0])
    assert torch.equal(FieldSet.build(fixed, qf, keys, H).body, torch.tensor([1]))   # default: the free bodies


@gpu
def test_a_box_floats_below_its_target_then_falls_when_the_field_goes_off():
    """ω = 6, cap 40 m/s²: the pull m k s / √(1 + s²k²/a²) balances gravity at s = g / (k √(1 − g²/a²)) = 0.281 m
    below the target; drag 12/s (critical damping) settles it well before the field goes off at 3 s."""
    from rodeo.contact.nedo_bridge import ContactParams
    from rodeo.solvers import newton
    from rodeo.solvers.problem import AbdParams, AbdProblem
    from rodeo.solvers.simulate import simulate
    bodies, q0 = AffineBodies.from_meshes([_box([0.0, 1.0, 0])], 1000.0, dtype=torch.float64)
    keys = [dict(start=0.0, target="lift", ramp=0.3, omega=6.0, height=1.0, drag=12.0, max_accel=40.0),
            dict(start=3.0, target="off")]
    f = FieldSet.build(bodies, q0, keys, H)
    problem = AbdProblem(bodies, q0, AbdParams(dt=H, contact=ContactParams(**CONTACT)), field=f)
    out = simulate(problem, q0, 420, newton.solve_step, max_iters=100, rel_tol=1e-9)
    y = out.q.cpu().numpy()[:, 0, 0, 1]
    held = 2.0 - 9.81 / (36 * (1 - (9.81 / 40) ** 2) ** 0.5)
    assert y[350:360] == pytest.approx(held, abs=5e-4)                  # settled before the switch
    fall = y[360:420] - y[359]                      # step 359 ends at 3.0 s: free fall from rest from then on
    n = np.arange(1, len(fall) + 1)
    assert np.allclose(fall, -9.81 * H * H * n * (n + 1) / 2, atol=2e-3)     # implicit Euler's fall


def test_a_piece_gets_the_same_target_whatever_order_the_pieces_come_in():
    keys = [FieldKey(start=0.0, target="lift", height=1.0, jitter=0.5, scatter=2.0),
            FieldKey(start=1.0, target="point", centre=(0.0, 3.0, 0.0), spread=0.5), FieldKey(start=2.0)]
    names, starts = ["Ledger_001", "Plank", "Standard_004"], np.array([[0.0, 1, 0], [1, 2, 0], [2, 0.5, 1]])
    a = targets(keys, names, starts, seed=7)
    b = targets(keys, names[::-1], starts[::-1], seed=7)
    assert np.allclose(a[0], b[0][::-1]) and np.allclose(a[1], b[1][::-1]) and a[2] is None and b[2] is None
    side = np.linalg.norm((a[0] - starts)[:, [0, 2]], axis=1)
    rise = (a[0] - starts)[:, 1]
    assert (side <= 2.0).all() and side.max() > 0 and ((rise >= 1.0) & (rise < 1.5)).all()
    assert not np.allclose(targets(keys, names, starts, seed=8)[0], a[0])    # the seed changes them
    bodies, q0 = _bodies(3)
    f = FieldSet.build(bodies, q0, keys, H, names=names, seed=7)
    assert np.allclose(f.targets[0].numpy(), targets(keys, names, q0[:, 0].numpy(), seed=7)[0])
