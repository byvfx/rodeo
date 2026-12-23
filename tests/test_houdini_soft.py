"""The bridge's Houdini constraints: glue that breaks by impulse as Houdini's does, Soft constraints, and glue that
turns into a Soft constraint when it breaks (bending metal, the user's RBD_19_5_bending_Metal.hip)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "houdini"))
sys.path.insert(0, str(REPO / "experiments"))

from rodeo.abd.bodies import AffineBodies  # noqa: E402
from rodeo.constraints.anchor import ConstraintSet  # noqa: E402
from rodeo.io import scene as S  # noqa: E402
from rodeo.scenes.primitives import box, transform  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_houdini_impulse_rule_matches_the_example_in_its_help():
    """dop/glueconrel, Propagation Rate: A gets 1000, rates 1 (A–B) and 0.5 (A–C), one round: A 400, B 400, C 200,
    so A–B gains 800 and A–C 600. Without propagation each bond gains both bodies' whole impulse."""
    q = torch.zeros(3, 4, 3, dtype=torch.float64)
    q[:, 1:] = torch.eye(3, dtype=torch.float64)
    q[:, 0] = torch.tensor([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]], dtype=torch.float64)
    cs = ConstraintSet.build(q, [0, 0], [1, 2], np.array([[0.5, 0, 0], [0, 0.5, 0]]), stiffness=1.0,
                             propagation_rate=torch.tensor([1.0, 0.5], dtype=torch.float64), propagation_iterations=1)
    cs.impact_rule = "houdini"
    cs._strike(None, torch.tensor([1000.0, 0.0, 0.0], dtype=torch.float64))
    np.testing.assert_allclose(cs.impact.numpy(), [800.0, 600.0])
    cs.propagation_iterations, cs.impact[:] = 0, 0.0
    cs._strike(None, torch.tensor([1000.0, 10.0, 0.0], dtype=torch.float64))
    np.testing.assert_allclose(cs.impact.numpy(), [1010.0, 1000.0])
    cs.impact_rule = "nonsense"
    with pytest.raises(ValueError, match="impact_rule"):
        cs._strike(None, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))


def scene_with(**columns):
    """Two 0.2 m cubes side by side (as in test_scene.two_boxes), two glue constraints, with Houdini columns."""
    meshes = [transform(box([0.2] * 3), None, [0.0, 0.1, 0.0]), transform(box([0.2] * 3), None, [0.2, 0.1, 0.0])]
    scene = dict(
        names=np.array(["left", "right"]), points=np.concatenate([m[0] for m in meshes]),
        triangles=np.concatenate([meshes[0][1], meshes[1][1] + len(meshes[0][0])]),
        point_piece=np.repeat([0, 1], [len(m[0]) for m in meshes]), active=np.array([1, 1]),
        density=np.array([8050.0, 8050.0]), v=np.zeros((2, 3)), w=np.zeros((2, 3)),
        c_a=np.array([0, 0]), c_b=np.array([1, 1]), c_point=np.array([[0.1, 0.05, 0.0], [0.1, 0.15, 0.0]]),
        c_name=np.array(["Glue", "Glue"]), c_strength=np.array([5000.0, -1.0]), c_area=np.array([np.nan, np.nan]),
        fps=np.float64(24.0))
    scene.update(columns)
    return scene


SOFT = dict(ca_next_constraint_name=np.array(["Soft", "Soft"]), ca_next_constraint_type=np.array(["all", "position"]),
            ca_stiffness=np.array([25.0, 25.0]), ca_dampingratio=np.array([1.0, 1.0]), ca_enableangular=np.array([1.0, 0.0]),
            ca_angularstiffness=np.array([10.0, 99.0]), ca_angulardampingratio=np.array([0.5, 0.5]),
            ca_restlength=np.array([0.0, 0.0]), ca_enableplasticity=np.array([1.0, 1.0]),
            ca_plasticthreshold=np.array([0.05, 0.05]), ca_plasticthresholdratio=np.array([1.0, 0.0]),
            ca_plasticrate=np.array([100.0, 100.0]), ca_plastichardening=np.array([1.0, 2.0]),
            ca_enableangularplasticity=np.array([1.0, 0.0]), ca_angularplasticthreshold=np.array([5.0, 5.0]),
            ca_angularplasticrate=np.array([100.0, 100.0]), ca_angularplastichardening=np.array([1.0, 1.0]),
            ca_impulse_halflife=np.array([0.1, np.nan]), ca_propagate_rate=np.array([1.0, np.nan]),
            ca_propagationiterations=np.array([1.0, 3.0]))


def test_old_scene_files_load_with_empty_houdini_columns(tmp_path):
    plain = scene_with()
    loaded = S.load_scene(S.save_scene(tmp_path / "old.npz", **plain))
    assert np.isnan(loaded["ca_stiffness"]).all() and len(loaded["ca_stiffness"]) == 2
    assert list(loaded["ca_next_constraint_name"]) == ["", ""]
    full = S.load_scene(S.save_scene(tmp_path / "new.npz", **scene_with(**SOFT)))
    assert list(full["ca_next_constraint_name"]) == ["Soft", "Soft"] and full["ca_plasticrate"][0] == 100.0
    with pytest.raises(ValueError, match="one value per constraint"):
        S.load_scene(S.save_scene(tmp_path / "bad.npz", **scene_with(ca_stiffness=np.array([1.0]))))


def bodies_of(scene):
    return AffineBodies.from_meshes(S.piece_meshes(scene), density=[float(d) for d in scene["density"]], device="cpu",
                                    dtype=torch.float64)


def test_soft_successors_take_houdinis_settings(tmp_path):
    scene = S.load_scene(S.save_scene(tmp_path / "s.npz", **scene_with(**SOFT)))
    bodies, _ = bodies_of(scene)
    plan = S.read_constraints(scene, bodies, {"stiffness_per_area": 2e8}, houdini=True)
    glue, successors = plan["arrays"]
    assert plan["switches"][0].tolist() == [0, 1] and plan["switches"][1].tolist() == [2, 3]
    assert plan["iterations"] == 3 and plan["ignored"] == {}
    # glue: Houdini's strength is the breaking impulse (−1: never), no force limit, the constraint's half-life
    assert glue["impact_strength"] == [5000.0, math.inf] and glue["strength"] == [math.inf, math.inf]
    assert glue["half_life"][0] == 0.1 and glue["half_life"][1] == math.inf and glue["propagation_rate"] == [1.0, 0.0]
    # Soft: frequency → k = μ ω² (μ = m/2 for two equal cubes), damping 2 ζ μ ω; the angular override on the first
    mu = 8050.0 * 0.2 ** 3 / 2
    w = 2 * math.pi * 25.0
    np.testing.assert_allclose(successors["stiffness"], [mu * w ** 2] * 2, rtol=1e-9)
    np.testing.assert_allclose(successors["damping"], [2 * mu * w] * 2, rtol=1e-9)
    j = 8050.0 * 0.2 ** 5 / 6 / 2                                            # cube inertia m a²/6, halved
    np.testing.assert_allclose(successors["rot_stiffness"][0], 0.5 * j * (2 * math.pi * 10.0) ** 2, rtol=1e-9)
    assert successors["rot_stiffness"][1] == 0.0                                 # type "position"
    # plasticity: a ratio of the rest length 0 is a threshold of 0; degrees → radians; off where disabled
    assert successors["plastic_threshold"] == [0.0, 0.05] and successors["plastic_rate"] == [100.0, 100.0]
    assert successors["plastic_hardening"] == [1.0, 2.0]
    assert successors["rot_plastic_threshold"][0] == pytest.approx(math.radians(5.0))
    assert successors["rot_plastic_threshold"][1] == math.inf and successors["rot_plastic_rate"][1] == 0.0
    # without the Houdini rule, `strength` stays a multiplier of the force strength
    plain = S.read_constraints(scene, bodies, {"stiffness_per_area": 2e8, "strength_per_area": 1.0})["arrays"][0]
    assert plain["impact_strength"] == [math.inf, math.inf] and plain["strength"][1] == math.inf
    assert plain["strength"][0] == pytest.approx(5000.0 * 0.2 ** 2 / 2)          # area: the face shared by 2 bonds


def test_what_is_not_read_is_reported(tmp_path):
    columns = dict(SOFT, ca_next_constraint_name=np.array(["ConeTwist", ""]), ca_restlength=np.array([0.0, 0.0]))
    scene = S.load_scene(S.save_scene(tmp_path / "s.npz", **scene_with(c_name=np.array(["Glue", "Hard"]), **columns)))
    bodies, _ = bodies_of(scene)
    plan = S.read_constraints(scene, bodies, {"stiffness_per_area": 2e8})
    assert plan["ignored"] == {"Hard": 1, "next ConeTwist": 1} and plan["switches"] is None
    soft = S.load_scene(S.save_scene(tmp_path / "t.npz", **scene_with(c_name=np.array(["Soft", "Soft"]), **SOFT)))
    assert len(S.read_constraints(soft, bodies, None)["arrays"]) == 1            # Soft primitives are read without glue
    bad = S.load_scene(S.save_scene(tmp_path / "u.npz", **scene_with(**dict(SOFT, ca_restlength=np.array([0.1, 0.0])))))
    with pytest.raises(ValueError, match="rest length"):
        S.read_constraints(bad, bodies, {"stiffness_per_area": 2e8})


@cuda
def test_glue_turns_soft_when_a_landing_breaks_it(tmp_path):
    """The glued pair dropped 0.3 m with Houdini's glue rule and a tiny breaking impulse: the landing breaks both
    bonds, both hand over to Soft constraints, and the run completes with the pair still together."""
    import solve_scene
    arrays = scene_with(**SOFT)
    arrays["points"] = arrays["points"] + [0.0, 0.3, 0.0]
    arrays["c_point"] = arrays["c_point"] + [0.0, 0.3, 0.0]
    arrays["c_strength"] = np.array([1e-6, 1e-6])
    path = S.save_scene(tmp_path / "drop.npz", **arrays)
    out = tmp_path / "rollout.npz"
    assert solve_scene.main([str(path), str(out), "--frames", "12", "--set", "houdini_glue=true"]) == 0
    metrics = json.loads(Path(f"{out}.json").read_text())
    assert metrics["broken"] >= 2 and metrics["switched"] == 2
    data = np.load(out)
    apart = np.linalg.norm(data["p"][-1, 0] - data["p"][-1, 1])
    assert apart == pytest.approx(0.2, abs=5e-3)
