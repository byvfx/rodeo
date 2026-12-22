"""Scene files from a DCC (rodeo/io/scene.py) and the bridge's solver entry (tools/houdini/solve_scene.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from rodeo.io import scene as S
from rodeo.scenes.primitives import box, convex_hull, transform
from rodeo.scenes.voronoi import voronoi_box

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "houdini"))
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def two_boxes(tmp_path, **changes):
    """Two 0.2 m cubes side by side, touching, glued by two constraints; the second one thrown upward."""
    meshes = [transform(box([0.2] * 3), None, [0.0, 0.1, 0.0]), transform(box([0.2] * 3), None, [0.2, 0.1, 0.0])]
    arrays = dict(
        names=np.array(["left", "right"]), points=np.concatenate([m[0] for m in meshes]),
        triangles=np.concatenate([meshes[0][1], meshes[1][1] + len(meshes[0][0])]),
        point_piece=np.repeat([0, 1], [len(m[0]) for m in meshes]), active=np.array([1, 1]),
        density=np.array([1000.0, 1000.0]), v=np.zeros((2, 3)), w=np.zeros((2, 3)),
        c_a=np.array([0, 0]), c_b=np.array([1, 1]), c_point=np.array([[0.1, 0.05, 0.0], [0.1, 0.15, 0.0]]),
        c_name=np.array(["Glue", "Glue"]), c_strength=np.array([np.nan, np.nan]), c_area=np.array([np.nan, np.nan]),
        fps=np.float64(24.0))
    arrays.update(changes)
    return S.save_scene(tmp_path / "scene.npz", **arrays)


def test_round_trip_and_checks(tmp_path):
    scene = S.load_scene(two_boxes(tmp_path))
    meshes = S.piece_meshes(scene)
    assert [len(v) for v, _ in meshes] == [8, 8] and all(f.max() == 7 for _, f in meshes)
    np.testing.assert_allclose(meshes[1][0].mean(0), [0.2, 0.1, 0.0], atol=1e-12)
    with pytest.raises(ValueError, match="missing"):
        S.save_scene(tmp_path / "bad.npz", names=np.array(["a"]))
    with pytest.raises(ValueError, match="unique"):
        S.load_scene(two_boxes(tmp_path, names=np.array(["a", "a"])))
    with pytest.raises(ValueError, match="piece that is not there"):
        S.load_scene(two_boxes(tmp_path, c_b=np.array([1, 2])))


def test_inset_moves_every_face_inward():
    v, f = box([0.2, 0.4, 0.6])
    w, g = S.inset(v, f, 0.01)
    np.testing.assert_allclose(np.abs(w).max(0), [0.09, 0.19, 0.29], atol=1e-12)     # each face moved 10 mm
    v, f = box([0.2, 0.4, 0.6], max_edge=0.05)                                         # vertices inside flat faces too
    w, g = S.inset(v, f, 0.01)
    np.testing.assert_allclose(np.abs(w), np.tile([0.09, 0.19, 0.29], (len(w), 1)), atol=1e-9)
    assert trimesh.Trimesh(w, g, process=False).volume == pytest.approx(0.18 * 0.38 * 0.58)
    same, g = S.inset(v, f, 0.0)
    np.testing.assert_array_equal(same, v)
    np.testing.assert_array_equal(g, f)


def test_inset_drops_a_face_that_shrinks_to_nothing():
    """A box with one corner cut off by a 2 mm facet: 10 mm further in, the facet is gone and the corner is sharp."""
    v, _ = box([0.2, 0.4, 0.6])
    corner = v.max(0)
    v = np.concatenate([v[(v != corner).any(1)], corner - 0.002 * np.eye(3)])
    w, g = S.inset(*convex_hull(v), 0.01)
    assert len(w) == 8
    np.testing.assert_allclose(np.abs(w), np.tile([0.09, 0.19, 0.29], (8, 1)), atol=1e-9)
    assert trimesh.Trimesh(w, g, process=False).volume == pytest.approx(0.18 * 0.38 * 0.58)


def test_inset_of_fractured_pieces_is_closed_and_clear_of_every_face():
    d = 0.0025
    for v, f in voronoi_box(40, (1.2, 0.8, 0.12), seed=0):
        v = v.astype(np.float32).astype(np.float64)                                    # Houdini's positions
        w, g = S.inset(v, f, d)
        m = trimesh.Trimesh(w, g, process=False)
        assert m.is_watertight and m.volume > 0 and (m.area_faces > 0).all()
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        big = np.linalg.norm(n, axis=1) > 1e-5                                         # slivers have no exact normal
        n = n[big] / np.linalg.norm(n[big], axis=1)[:, None]
        depth = ((v[f[big, 0]][:, None] - w[None]) * n[:, None]).sum(2)                # of each new vertex below each face
        assert depth.min() > d - 2e-5
        assert (np.sort(depth, axis=0)[2] < d + 2e-5).all()                            # and on three moved faces: no more lost


def test_inset_of_a_decomposed_piece_shrinks_every_convex_part():
    """An L as two touching boxes in one piece, plus a sliver too thin to survive."""
    parts = [transform(box([0.3, 0.1, 0.1]), None, [0.15, 0.05, 0.05]), transform(box([0.1, 0.2, 0.1]), None, [0.05, 0.2, 0.05]),
             transform(box([0.1, 0.004, 0.1]), None, [0.2, 0.102, 0.05])]
    v = np.concatenate([p for p, _ in parts])
    f = np.concatenate([t + 8 * k for k, (_, t) in enumerate(parts)])
    w, g = S.inset(v, f, 0.01)
    m = trimesh.Trimesh(w, g, process=False)
    assert len(w) == 16 and m.is_watertight
    assert m.volume == pytest.approx(0.28 * 0.08 * 0.08 + 0.08 * 0.18 * 0.08)
    with pytest.raises(ValueError, match="nothing is left"):
        S.inset(*parts[2], 0.0025)


def test_inset_takes_a_flat_convex_part_by_its_hull():
    """A part of the 19.5 bending tube's Convex Decomposition (piece5, 0.2 cm³; positions rounded to 0.1 mm³): convex,
    but some triangles are so thin that their planes point the wrong way. Its hull's planes shrink it to nothing,
    so in a piece it is dropped; a bigger inset of a good part still works the same."""
    v = np.array([[0.0482709, -0.0045316, -0.0160276], [-0.0253979, -0.0038564, 0.0103488], [-0.0294049, -0.0038045, 0.0117777],
                  [-0.0173232, 0.001198, 0.0055231], [0.0344328, 0.001198, -0.0131861], [0.0344328, 0.001198, -0.0124076],
                  [0.0085586, 0.0046055, -0.0038941], [-0.0219764, -0.0007293, 0.0083728], [-0.0173232, 0.001198, 0.0062362],
                  [-0.022828, -0.0010812, 0.0083728], [0.0085586, 0.0046055, -0.0051161]])
    f = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 6], [0, 6, 1], [1, 7, 2], [1, 6, 7], [2, 7, 8], [2, 8, 9],
                  [2, 9, 3], [3, 9, 8], [8, 6, 10], [3, 10, 4], [10, 6, 5], [6, 8, 7], [5, 4, 10], [10, 3, 8]])
    with pytest.raises(ValueError, match="nothing is left"):
        S.inset(v, f, 0.0025)
    w, g = S.inset(v, f, 0.0002)
    assert trimesh.Trimesh(w, g, process=False).is_watertight and (w.max(0) < v.max(0)).all()
    good = transform(box([0.1] * 3), None, [0.3, 0.0, 0.0])
    w, g = S.inset(np.concatenate([v, good[0]]), np.concatenate([f, good[1] + len(v)]), 0.0025)
    assert len(w) == 8 and trimesh.Trimesh(w, g, process=False).volume == pytest.approx(0.095 ** 3)


def test_inset_keeps_a_cavity_open():
    """A hollow box: its inner surface faces inward, so the wall gets thinner from both sides."""
    v, f = box([0.4] * 3)
    u, _ = box([0.2] * 3)
    w, g = S.inset(np.concatenate([v, u]), np.concatenate([f, f[:, ::-1] + 8]), 0.01)
    assert trimesh.Trimesh(w, g, process=False).volume == pytest.approx(0.38 ** 3 - 0.22 ** 3)


def test_inset_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="nothing is left"):
        S.inset(*box([0.2, 0.4, 0.004]), 0.0025)
    outline = np.array([(0, 0), (0.3, 0), (0.3, 0.1), (0.1, 0.1), (0.1, 0.3), (0, 0.3)])      # an L, not convex
    v = np.concatenate([np.c_[outline, np.zeros(6)], np.c_[outline, np.full(6, 0.1)]])
    cap = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)])
    side = [t for i in range(6) for j in [(i + 1) % 6] for t in ((i, j, j + 6), (i, j + 6, i + 6))]
    f = np.concatenate([cap[:, ::-1], cap + 6, side])
    w, g = S.inset(v, f, 0.01)
    assert trimesh.Trimesh(w, g, process=False).volume == pytest.approx((0.28 * 0.08 + 0.08 * 0.2) * 0.08)
    with pytest.raises(ValueError, match="folds"):
        S.inset(v, f, 0.06)


def test_glue_columns_area_and_strength(tmp_path):
    scene = S.load_scene(two_boxes(tmp_path, c_strength=np.array([2.0, -1.0])))
    volumes = [0.008, 0.008]
    c = S.glue_columns(scene, volumes, stiffness_per_area=1e8, strength_per_area=1e4)
    area = 0.008 ** (2 / 3) / 2                          # the face of the smaller piece, shared by the pair's 2 constraints
    np.testing.assert_allclose(c["stiffness"], [1e8 * area] * 2)
    np.testing.assert_allclose(c["strength"][0], 1e4 * area * 2.0)
    assert np.isinf(c["strength"][1]) and np.isinf(c["rot_strength"][1])         # negative strength: unbreakable
    assert c["rest"] == [0.0, 0.0] and c["a"] == [0, 0] and c["b"] == [1, 1]
    scene = S.load_scene(two_boxes(tmp_path, c_area=np.array([0.03, np.nan]), c_b=np.array([1, -1])))
    c = S.glue_columns(scene, volumes, stiffness_per_area=1e8)
    np.testing.assert_allclose(c["stiffness"], [1e8 * 0.03, 1e8 * 0.008 ** (2 / 3)])   # given area; alone to the world
    assert np.isinf(c["strength"]).all()
    scene = S.load_scene(two_boxes(tmp_path, c_name=np.array(["Hard", "Spring"])))
    assert S.glue_columns(scene, volumes, stiffness_per_area=1e8) is None


@cuda
def test_solve_scene_glued_pair_falls_together(tmp_path):
    """The bridge's entry point on the two glued cubes, dropped from 0.3 m: complete, they stay together."""
    import solve_scene
    path = two_boxes(tmp_path, points=S.load_scene(two_boxes(tmp_path))["points"] + [0.0, 0.3, 0.0],
                     c_point=np.array([[0.1, 0.35, 0.0], [0.1, 0.45, 0.0]]))
    out = tmp_path / "rollout.npz"
    assert solve_scene.main([str(path), str(out), "--frames", "8", "--set", "glue.strength_per_area=.inf"]) == 0
    data = np.load(out)
    assert list(data["names"]) == ["left", "right"] and len(data["p"]) == 9 and float(data["fps"]) == 24.0
    assert json.loads(Path(f"{out}.json").read_text())["broken_per_frame"] == [0] * 9      # one count per stored frame
    fall = data["p"][0, :, 1] - data["p"][-1, :, 1]
    assert (fall > 0.2).all()                                             # 8 frames at 24 fps: about 0.3 m with the landing
    apart = np.linalg.norm(data["p"][:, 0] - data["p"][:, 1], axis=1)
    np.testing.assert_allclose(apart, 0.2, atol=2e-3)
    with pytest.raises(ValueError, match="does not divide"):
        solve_scene.main([str(two_boxes(tmp_path, fps=np.float64(25.0))), str(out)])


def test_solve_scene_options(tmp_path):
    """--set reads numbers YAML would leave as text; closing the pipe stops a run; only glue and Soft count as read."""
    import os

    import solve_scene
    cfg = {"glue": {"strength_per_area": 1.0}}
    solve_scene.override(cfg, ["solvers.newton.rel_tol=1e-06", "glue.strength_per_area=.inf", "ground=null", "solver=hybrid"])
    assert cfg == {"solvers": {"newton": {"rel_tol": 1e-6}}, "glue": {"strength_per_area": float("inf")},
                   "ground": None, "solver": "hybrid"}
    read, write = os.pipe()
    stopped = solve_scene.stop_on_eof(read)
    assert not stopped.wait(0.1)
    os.close(write)
    assert stopped.wait(5.0)
    os.close(read)
    scene = S.load_scene(two_boxes(tmp_path, c_name=np.array(["glue", "Hard"])))
    assert S.read_constraints(scene, None, None)["ignored"] == {"Hard": 1}
    assert S.read_constraints(S.load_scene(two_boxes(tmp_path)), None, None)["ignored"] == {}


def test_contact_is_stiff_enough_to_carry_the_scene():
    """One contact point's largest force (stiffness · radius) covers the weight of everything that moves."""
    from types import SimpleNamespace

    import solve_scene
    bodies = SimpleNamespace(mass=torch.tensor([600.0, 1.0, 5000.0]), static=torch.tensor([False, False, True]))
    cfg = {"gravity": 10.0, "contact_ceiling": 2.0, "contact": {"stiffness": 1.0e6, "radius": 0.002}}
    assert solve_scene.contact_stiffness(bodies, cfg) == pytest.approx(2 * 6010 / 0.002)
    bodies.mass[0] = 1.0
    assert solve_scene.contact_stiffness(bodies, cfg) == 1.0e6           # light scenes keep the set value
    bodies.mass[0] = 600.0
    assert solve_scene.contact_stiffness(bodies, {**cfg, "contact_ceiling": None}) == 1.0e6


@cuda
def test_only_moving_pieces_are_subdivided(tmp_path):
    import solve_scene
    cfg = {"fps": 120, "inset": 0.0025, "max_edge": 0.04}
    bodies, *_ = solve_scene.build(S.load_scene(two_boxes(tmp_path, active=np.array([1, 0]))), cfg)
    moving, still = np.bincount(bodies.face_body.cpu().numpy())
    assert moving > 100 and still == 12
