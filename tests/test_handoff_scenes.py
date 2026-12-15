"""Phase 3 handoff scenes: the pre-fractured glass and the slab across two supports (`rodeo.scenes.fracture`)."""
import numpy as np
import trimesh

from rodeo.scenes import fracture


def _solid(mesh):
    m = trimesh.Trimesh(*mesh, process=False)
    return m.is_watertight and m.is_convex and m.volume > 0


def _outside(mesh, points):
    """How far each point is beyond the farthest face plane of a convex mesh (negative inside)."""
    v, f = mesh
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    return ((np.atleast_2d(points)[:, None, :] - v[f[:, 0]][None]) * n[None]).sum(2).max(1)


def _clear(meshes, a, b):
    """Smallest plane distance from the vertices of piece a to piece b."""
    return float(_outside(meshes[b], meshes[a][0]).min())


def test_glass_is_a_closed_cup_of_convex_pieces_glued_across_every_gap():
    seg, rows, gap = 10, 4, 0.005
    meshes, meta = fracture.glued_glass(segments=seg, rows=rows, gap=gap, tilt_degrees=0.0, drop=0.05)
    g = meta["glue"]
    assert len(meshes) == seg * (rows + 1) and all(_solid(m) for m in meshes)
    assert len(g["a"]) == seg + 2 * seg * rows and len(meta["pins"]["a"]) == 0     # base ring, rings, columns
    assert min(float(v[:, 1].min()) for v, _ in meshes) == 0.05
    assert (meta["velocity"][:, 1] == -3.0).all()
    for a, b, p, area in zip(g["a"], g["b"], g["points"], g["area"]):
        assert a != b and area > 0
        d = _clear(meshes, a, b)
        assert 0.6 * gap < d < 1.6 * gap                                  # glued pieces face each other across the gap
        for i in (a, b):                                                  # and the anchor lies in the gap
            away = float(_outside(meshes[i], p)[0])
            assert 0.2 * gap < away < 1.2 * gap


def test_glass_tilt_turns_pieces_and_anchors_together():
    flat = fracture.glued_glass(tilt_degrees=0.0)
    tilted = fracture.glued_glass(tilt_degrees=25.0)
    k = 17
    centre = lambda scene: scene[0][scene[1]["glue"]["a"][k]][0].mean(0)   # noqa: E731
    d0 = np.linalg.norm(flat[1]["glue"]["points"][k] - centre(flat))
    d1 = np.linalg.norm(tilted[1]["glue"]["points"][k] - centre(tilted))
    assert abs(d0 - d1) < 1e-12
    assert abs(min(float(v[:, 1].min()) for v, _ in tilted[0]) - 0.05) < 1e-12


def test_slab_rests_over_two_fixed_supports_under_a_weight():
    meshes, meta = fracture.loaded_slab(count=20)
    static = meta["static"]
    assert len(meshes) == 23 and static.tolist() == [False] * 20 + [True, True, False]
    assert all(_solid(m) for m in meshes) and len(meta["density"]) == 23
    slab = np.vstack([v for v, _ in meshes[:20]])
    low, high = slab[:, 1].min(), slab[:, 1].max()
    for s in (20, 21):
        v = meshes[s][0]
        assert abs(v[:, 1].min()) < 1e-12 and 0.003 < low - v[:, 1].max() < 0.005      # on the floor, under the slab
        assert slab[:, 0].min() - 1e-9 <= v[:, 0].min() and v[:, 0].max() <= slab[:, 0].max() + 1e-9
    w = meshes[22][0]
    assert 0.01 < w[:, 1].min() - high < 0.02 and abs(w[:, 0].mean()) < 1e-9
    g = meta["glue"]
    assert max(max(g["a"]), max(g["b"])) < 20 and (g["points"][:, 1] > low).all() and (g["points"][:, 1] < high).all()
