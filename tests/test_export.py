"""Phase 1.5: npz export round-trip and the Houdini packed-primitive convention."""
import numpy as np
import torch
import trimesh

from rbdnedo.abd.bodies import AffineBodies
from rbdnedo.io.export import houdini_packed_transform, save_rollout, world_points


def test_npz_roundtrip_and_houdini_convention(tmp_path):
    meshes = []
    for c in ([0, 0.5, 0], [0.4, 0.2, 0.1], [-0.3, 0.9, 0.2]):
        m = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
        meshes.append((np.asarray(m.vertices) + c, np.asarray(m.faces)))
    bodies, q0 = AffineBodies.from_meshes(meshes, density=1000.0, device="cpu", dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    q = torch.stack([q0, q0 + 0.2 * torch.randn(q0.shape, generator=g, dtype=torch.float64),
                     q0 + 0.2 * torch.randn(q0.shape, generator=g, dtype=torch.float64)])
    path = save_rollout(tmp_path / "roll.npz", bodies, q, dt=1 / 120)
    data = np.load(path, allow_pickle=False)
    assert list(data["names"]) == ["piece0", "piece1", "piece2"]
    assert np.isclose(float(data["fps"]), 120.0)
    for f in range(3):
        np.testing.assert_allclose(world_points(data, f), bodies.positions(q[f]).numpy(), atol=1e-12)
    np.testing.assert_allclose(data["rest_points"], np.concatenate([v for v, _ in meshes]), atol=1e-12)

    # Emulate Houdini: packed prim with an arbitrary pivot draws x = P + (x_rest − pivot) @ M (row vectors)
    vb = data["vertex_body"]
    pivot = data["com_rest"] + np.array([[0.01, -0.02, 0.03], [0, 0, 0], [0.05, 0.05, -0.01]])
    P, M = houdini_packed_transform(data, 2, pivot)
    drawn = P[vb] + np.einsum("nj,nji->ni", data["rest_points"] - pivot[vb], M[vb])
    np.testing.assert_allclose(drawn, bodies.positions(q[2]).numpy(), atol=1e-12)
