"""Weld on contact (rodeo/constraints/weld.py): the pairs it finds, and a box that holds up the box welded under it."""
import numpy as np
import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.constraints.field import FieldSet
from rodeo.constraints.weld import WeldSet, touching_pairs
from test_field import CONTACT
from test_joints import H, _box, gpu


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


class Contacts:
    def __init__(self, v, f, ea, eb):
        self.vertex_ids, self.face_ids, self.edge_a, self.edge_b = map(np.array, (v, f, ea, eb))


def test_one_bond_per_pair_of_different_free_bodies():
    """Vertex 0 (body 0) on face 0 (body 1), twice; vertex 1 (body 1) on face 1 (body 0): one bond for 0–1. Body 2
    touches static body 3: none. Edges of bodies 0 and 2 crossing: one bond at the middle of their closest points."""
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1],
                  [0.5, -1, 0.5], [0.5, 1, 0.5], [9, 9, 9]], float)
    vb = np.array([0, 1, 1, 0, 2, 2, 0, 0, 3])
    faces = np.array([[1, 2, 2], [3, 0, 0], [8, 8, 8]])
    edges = np.array([[4, 5], [6, 7]])
    a, b, p = touching_pairs(x, vb, faces, edges, Contacts([0, 0, 1, 4], [0, 0, 1, 2], [1], [0]),
                             static=[False, False, False, True])
    assert sorted(zip(a.tolist(), b.tolist())) == [(0, 1), (0, 2)]
    np.testing.assert_allclose(p[list(zip(a, b)).index((0, 2))], [0.5, 0.0, 0.75])   # halfway between (.5,0,1), (.5,0,.5)


def test_nothing_until_it_is_due():
    bodies, q0 = AffineBodies.from_meshes([_box([0.0, 1.0, 0])], 1000.0, device="cpu", dtype=torch.float64)
    w = WeldSet(at=2 * H, h=H)
    d, i, b = w.hessian(q0, H)
    assert float(d.abs().sum()) == 0 and len(i) == 0 and float(w.gradient(q0, H).abs().sum()) == 0
    w.update(q0, H)
    assert not w.due
    w.update(q0, H)
    assert w.due and w.active is None             # no bonds for the CG solver's clusters yet


@gpu
def test_a_box_held_by_the_field_holds_up_the_box_welded_under_it():
    """Box 1 hangs 1 mm under box 0, which the field holds in place. Welded after the first step, box 1 stays
    where it is; without the weld it falls to the ground."""
    from rodeo.contact.nedo_bridge import ContactParams
    from functools import partial

    from rodeo.solvers import block_descent, newton
    from rodeo.solvers.problem import AbdParams, AbdProblem
    from rodeo.solvers.simulate import simulate

    def run(weld, solver="newton"):
        bodies, q0 = AffineBodies.from_meshes([_box([0.0, 1.0, 0]), _box([0.0, 0.899, 0])], 1000.0, dtype=torch.float64)
        keys = [dict(start=0.0, target="lift", omega=60.0, drag=120.0)]        # held where it starts, 5 mm sag
        f = FieldSet.build(bodies, q0, keys, H, body=[0])
        w = WeldSet(at=H, h=H) if weld else None
        problem = AbdProblem(bodies, q0, AbdParams(dt=H, contact=ContactParams(**CONTACT)), field=f, weld=w)
        step = newton.solve_step if solver == "newton" else partial(block_descent.solve_step, inner="cg", cg_iters=100)
        out = simulate(problem, q0, 120, step, max_iters=100, rel_tol=1e-9)
        return out.q.cpu().numpy()[:, 1, 0, 1], problem.counters.get("welded", 0)

    held, welded = run(True)
    assert welded == 1
    assert abs(held[-1] - 0.899) < 0.01                       # hangs from box 0 (the field sags it a little)
    held_cg, _ = run(True, "cg")                             # the CG solver clusters the welded pair
    assert abs(held_cg[-1] - 0.899) < 0.01
    fell, _ = run(False)
    assert fell[-1] < 0.06                                    # falls to the ground (y = 0): the box is 0.1 m
