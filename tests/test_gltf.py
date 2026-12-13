"""Animated glTF export: every key of every piece survives, and nodes reproduce the rollout."""
import numpy as np
import trimesh

from rodeo.io.gltf import accessor_array, continuous, nearest_rotation, quaternions, read_glb, write_glb


def rotation_matrix(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def random_rotations(rng, shape):
    q = rng.normal(size=(*shape, 4))
    return rotation_matrix(q / np.linalg.norm(q, axis=-1, keepdims=True))


def rollout(rng, frames=7):
    """Three boxes: one tumbling, one turning by 1e-6 rad per frame, one lying exactly on its side."""
    points, faces, body, com = [], [], [], []
    for b, centre in enumerate(([0.0, 0.5, 0.0], [0.4, 0.2, 0.1], [-0.3, 0.9, 0.2])):
        box = trimesh.creation.box(extents=[0.1, 0.2, 0.3])
        faces.append(np.asarray(box.faces) + sum(len(p) for p in points))
        points.append(np.asarray(box.vertices) + centre)
        body.append(np.full(len(box.vertices), b))
        com.append(centre)
    A = random_rotations(rng, (frames, 3))
    angle = 1e-6 * np.arange(frames)
    A[:, 1] = np.stack([np.stack([np.cos(angle), -np.sin(angle), 0 * angle], -1),
                        np.stack([np.sin(angle), np.cos(angle), 0 * angle], -1),
                        np.stack([0 * angle, 0 * angle, 1 + 0 * angle], -1)], -2)
    A[:, 2] = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    A[0] = np.eye(3)
    A[1:, 0] += 1e-3 * rng.normal(size=(frames - 1, 3, 3))      # a little stretch, as the ABD penalty leaves
    return {
        "names": np.array(["piece0", "piece1", "piece2"]), "p": np.array(com) + rng.normal(size=(frames, 3, 3)),
        "A": A, "com_rest": np.array(com), "rest_points": np.concatenate(points), "faces": np.concatenate(faces),
        "vertex_body": np.concatenate(body), "dt": 1 / 60, "fps": 60.0,
    }


def test_quaternions_reproduce_rotations():
    rng = np.random.default_rng(0)
    R = random_rotations(rng, (500,))
    # Include half turns, where the trace formula alone breaks down.
    R[:3] = np.diag([1.0, -1, -1]), np.diag([-1.0, 1, -1]), np.diag([-1.0, -1, 1])
    q = quaternions(R)
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(rotation_matrix(q), R, atol=1e-12)
    smooth = continuous(quaternions(random_rotations(rng, (50, 4))))
    assert (np.einsum("fbi,fbi->fb", smooth[1:], smooth[:-1]) >= 0).all()


def test_glb_roundtrip_keeps_every_key(tmp_path):
    rng = np.random.default_rng(1)
    data = rollout(rng)
    frames = len(data["p"])
    camera = {"matrix": np.eye(4), "yfov": 0.4, "aspect": 16 / 9}
    path = write_glb(tmp_path / "roll.glb", data, camera=camera, ground={"centre": (0.0, 0.0), "half": 5.0, "y": 0.0})
    gltf, binary = read_glb(path)

    assert [a["name"] for a in gltf["animations"]] == ["Scene"]
    animation = gltf["animations"][0]
    assert len(animation["channels"]) == 2 * 3          # translation and rotation for each piece, none dropped
    node_names = [n["name"] for n in gltf["nodes"]]
    assert node_names == ["piece0", "piece1", "piece2", "ground", "camera"]
    R = nearest_rotation(data["A"])
    face_body = data["vertex_body"][data["faces"][:, 0]]
    keys = {}
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        times = accessor_array(gltf, binary, sampler["input"])
        np.testing.assert_allclose(times, np.arange(frames) / 60.0, atol=1e-7)
        values = accessor_array(gltf, binary, sampler["output"])
        assert len(values) == frames
        keys[channel["target"]["node"], channel["target"]["path"]] = values.astype(np.float64)
    for b in range(3):
        np.testing.assert_allclose(keys[b, "translation"], data["p"][:, b], atol=1e-6)
        np.testing.assert_allclose(rotation_matrix(keys[b, "rotation"]), R[:, b], atol=1e-6)
        assert (np.einsum("fi,fi->f", keys[b, "rotation"][1:], keys[b, "rotation"][:-1]) > 0).all()
        # The node draws the same surface as the file, up to the stretch that a rotation cannot hold.
        primitive = gltf["meshes"][gltf["nodes"][b]["mesh"]]["primitives"][0]
        local = accessor_array(gltf, binary, primitive["attributes"]["POSITION"]).astype(np.float64)
        normal = accessor_array(gltf, binary, primitive["attributes"]["NORMAL"]).astype(np.float64)
        corners = data["rest_points"][data["faces"][face_body == b]].reshape(-1, 3)
        for f in range(frames):
            drawn = keys[b, "translation"][f] + local @ rotation_matrix(keys[b, "rotation"][f]).T
            np.testing.assert_allclose(drawn, data["p"][f, b] + (corners - data["com_rest"][b]) @ R[f, b].T, atol=1e-5)
        assert (np.einsum("ni,ni->n", normal, local) > 0).all()      # box centred on its node: normals point out
    # The slowly turning box keeps its 1e-6 rad steps (a DCC exporter would call this channel constant).
    assert np.ptp(keys[1, "rotation"][:, 2]) > 1e-6

    assert gltf["cameras"][0]["perspective"]["yfov"] == 0.4
    assert gltf["buffers"][0]["byteLength"] == len(binary)
    for accessor in gltf["accessors"]:
        view = gltf["bufferViews"][accessor["bufferView"]]
        assert view["byteOffset"] % 4 == 0 and view["byteOffset"] + view["byteLength"] <= len(binary)
