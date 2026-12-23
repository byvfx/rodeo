import numpy as np
import pytest

from rodeo.scenes.tetmesh import cuboid_tets, random_rotation, tetrahedralize_surface
from rodeo.scenes.voronoi import voronoi_box
from rodeo.scenes.tet_probe import build
from rodeo import metrics as M


def _tet_volumes(v, t):
    return np.linalg.det(v[t[:, 1:]] - v[t[:, :1]]) / 6


def test_cuboid_volume_and_orientation():
    v, t = cuboid_tets(3, 0.1)
    vol = _tet_volumes(v, t)
    assert (vol > 0).all()
    assert vol.sum() == pytest.approx(1e-3, rel=1e-9)


def test_voronoi_partitions_box():
    chunks = voronoi_box(20, (0.4, 0.3, 0.2), seed=1)
    total = 0.0
    for verts, faces in chunks:
        c = verts.mean(0)
        signed = np.einsum("ij,ij->i", verts[faces[:, 0]] - c,
                           np.cross(verts[faces[:, 1]] - c, verts[faces[:, 2]] - c)) / 6
        assert (signed > -1e-12).all()  # outward winding
        total += signed.sum()
    assert total == pytest.approx(0.4 * 0.3 * 0.2, rel=1e-6)


def test_voronoi_fracture_with_seeds_closer_than_the_gap():
    """Seeds 3.8 mm apart with a 5 mm gap: the seed lies outside its own pulled-back cell, which Qhull
    rejected as its interior point. Every cell must still come out, with the gap kept."""
    from scipy.spatial import Delaunay
    from rodeo.scenes.voronoi import voronoi_fracture
    chunks, bonds = voronoi_fracture(3, (0.02, 0.02, 0.02), seed=1, gap=0.005)
    assert len(chunks) == 3 and all(len(v) >= 4 for v, _ in chunks)
    for i, (vi, _) in enumerate(chunks):
        for vj, _ in chunks[i + 1:]:
            assert not (Delaunay(vi).find_simplex(vj) >= 0).any()      # no corner of one inside another


def test_tetgen_chunk_volume():
    verts, faces = voronoi_box(8, (0.3, 0.3, 0.3), seed=2)[0]
    c = verts.mean(0)
    hull = np.einsum("ij,ij->i", verts[faces[:, 0]] - c,
                     np.cross(verts[faces[:, 1]] - c, verts[faces[:, 2]] - c)).sum() / 6
    n, t = tetrahedralize_surface(verts, faces, max_volume=hull / 30)
    vol = _tet_volumes(n, t)
    assert (vol > 0).all()
    assert vol.sum() == pytest.approx(hull, rel=1e-6)


def test_rigidity_zero_for_rigid_motion():
    rng = np.random.default_rng(0)
    v, _ = cuboid_tets(2, 0.1)
    frames = np.stack([v, v @ random_rotation(rng).T + [1, 2, 3]])
    r = M.rigidity_drift(v, frames, np.zeros(len(v), int))
    assert r["orth_max"].max() < 1e-9
    assert r["nonaffine_rel_max"].max() < 1e-9
    stretched = v * [1.1, 1.0, 1.0]
    r = M.rigidity_drift(v, stretched[None], np.zeros(len(v), int))
    assert r["orth_max"][0] == pytest.approx(1.1**2 - 1, rel=1e-6)


def _cube_surface(offset):
    import trimesh
    b = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    return np.asarray(b.vertices) + offset, np.asarray(b.faces)


def test_intersection_counter():
    va, fa = _cube_surface([0, 0, 0])
    for offset, expect_hit in (([0.05, 0.02, 0.01], True), ([0.2, 0, 0], False)):
        vb, fb = _cube_surface(offset)
        pts = np.vstack([va, vb])
        faces = np.vstack([fa, fb + len(va)])
        body = np.r_[np.zeros(len(fa), int), np.ones(len(fb), int)]
        n = M.IntersectionCounter(faces, body)(pts)
        assert (n > 0) == expect_hit


def test_penetration_depth():
    va, fa = _cube_surface([0, 0, 0])
    vb, fb = _cube_surface([0.01, 0.09, 0.01])  # corners overlap the first cube by 10 mm
    pts = np.vstack([va, vb])
    faces = np.vstack([fa, fb + len(va)])
    fbody = np.r_[np.zeros(len(fa), int), np.ones(len(fb), int)]
    vbody = np.r_[np.zeros(len(va), int), np.ones(len(vb), int)]
    d = M.penetration_depths(pts, faces, fbody, vbody)
    assert d.max() == pytest.approx(0.01, abs=1e-5)
    pts[len(va):, 1] += 0.02  # now 10 mm apart
    assert M.penetration_depths(pts, faces, fbody, vbody).max() == 0.0


def test_penetration_depth_uses_the_winding_number():
    """Points beside a closed but folded piece (a Voronoi piece whose inset turned a small face over). Looking at
    which side of the surface axis-aligned rays meet puts them up to 11 mm inside; their winding number is 0."""
    piece = np.array([[37, 66, -46], [76, 66, 69], [-3, -34, -46], [41, -21, 69], [-4, -55, 69], [-31, 66, 69],
                      [-48, 66, -46], [-22, -51, -46], [-24, -50, -46], [-24, -48, -57]]) / 1000
    faces = np.array([[5, 1, 0], [2, 8, 7], [3, 4, 9], [2, 0, 1], [1, 5, 4], [6, 7, 9], [8, 9, 7], [6, 4, 5],
                      [6, 9, 4], [4, 3, 1], [1, 3, 2], [3, 8, 2], [3, 9, 8], [2, 6, 0], [2, 7, 6], [0, 6, 5]])
    tet = np.array([[0, 0, 0], [0, 0, 1e-4], [0, 1e-4, 0], [1e-4, 0, 0]])
    tet_faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    face_body = np.repeat([0, 1], [len(faces), len(tet_faces)])
    vertex_body = np.repeat([0, 1], [len(piece), len(tet)])
    for at, inside in (([-0.035, -0.045, -0.05], False), ([-0.035, -0.04, -0.05], False),
                       ([-0.035, -0.035, -0.05], False), ([0.0, 0.02, 0.02], True)):
        d = M.penetration_depths(np.vstack([piece, tet + at]), np.vstack([faces, tet_faces + len(piece)]),
                                 face_body, vertex_body)[len(piece):]
        assert ((d > 0) == inside).all(), (at, d)


def test_probe_scenes_build_without_overlap():
    for params in ({"kind": "cube"}, {"kind": "stack", "count": 5}, {"kind": "pile", "count": 50, "seed": 0}):
        s = build(params)
        assert (_tet_volumes(s.rest, s.tets) > 0).all()
        assert s.rest[:, 1].min() > 0  # above the ground
        lo = np.array([s.rest[s.vertex_body == b].min(0) for b in range(s.num_bodies)])
        hi = np.array([s.rest[s.vertex_body == b].max(0) for b in range(s.num_bodies)])
        if params["kind"] != "pile":
            continue
        # each chunk lives in its own grid cell, so axis-aligned boxes of different chunks are disjoint
        overlap = ((lo[:, None] < hi[None]) & (lo[None] < hi[:, None])).all(-1)
        np.fill_diagonal(overlap, False)
        assert not overlap.any()
