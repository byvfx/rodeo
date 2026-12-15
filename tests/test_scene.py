"""Scene files from a DCC (rodeo/io/scene.py) and the bridge's solver entry (tools/houdini/solve_scene.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rodeo.io import scene as S
from rodeo.scenes.primitives import box, transform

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
    w = S.inset(v, f, 0.01)
    np.testing.assert_allclose(np.abs(w).max(0), [0.09, 0.19, 0.29], atol=1e-12)     # each face moved 10 mm
    v, f = box([0.2, 0.4, 0.6], max_edge=0.05)                                         # vertices inside flat faces too
    w = S.inset(v, f, 0.01)
    np.testing.assert_allclose(np.abs(w).max(0), [0.09, 0.19, 0.29], atol=1e-9)
    on_face = np.isclose(np.abs(v[:, 0]), 0.1)
    np.testing.assert_allclose(np.abs(w[on_face, 0]), 0.09, atol=1e-9)
    np.testing.assert_array_equal(S.inset(v, f, 0.0), v)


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
    fall = data["p"][0, :, 1] - data["p"][-1, :, 1]
    assert (fall > 0.2).all()                                             # 8 frames at 24 fps: about 0.3 m with the landing
    apart = np.linalg.norm(data["p"][:, 0] - data["p"][:, 1], axis=1)
    np.testing.assert_allclose(apart, 0.2, atol=2e-3)
    with pytest.raises(ValueError, match="does not divide"):
        solve_scene.main([str(two_boxes(tmp_path, fps=np.float64(25.0))), str(out)])
