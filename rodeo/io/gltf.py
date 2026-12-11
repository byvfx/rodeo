"""Animated glTF (.glb) of a rollout: one node per piece, translation and rotation keyed on every frame.

Needs numpy only and has no imports from this package, so Blender's Python can load it by path
(tools/blender/rodeo_import.py does). Godot and Unreal import the result.

Why not a DCC's own exporter: Blender's glTF exporter drops a rotation channel whose quaternion
components all stay within 1e-4 of each other, which loses the last 0.01 degrees of a settling brick.
This writer keeps every key of every piece.

Conventions
  * glTF is y-up and right-handed, like the rollout file, so positions are written as they are.
  * A node holds translation, rotation and scale only. The file's affine matrix A is replaced by its
    nearest rotation R (polar decomposition); `nearest_rotation` is exposed so callers can report the
    difference. A vertex is drawn at  p + R (x_rest - com_rest).
  * Stored frame f is at time f / fps. One animation, named "Scene", drives all pieces.
  * Each triangle gets its own three vertices and the face normal, so flat faces shade flat.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

FLOAT, UNSIGNED_INT = 5126, 5125
ARRAY_BUFFER = 34962


def nearest_rotation(A: np.ndarray) -> np.ndarray:
    """Closest rotation matrix to each (..., 3, 3) matrix (polar decomposition, det +1)."""
    U, _, Vt = np.linalg.svd(A)
    flip = np.linalg.det(U @ Vt) < 0
    U[flip, :, -1] *= -1
    return U @ Vt


def quaternions(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation matrices (column-vector convention) -> (..., 4) unit quaternions, xyzw."""
    R = np.asarray(R, dtype=np.float64)
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    # Four candidate formulas; take the one with the largest denominator for each matrix.
    candidates = np.stack([
        np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1],
                  1.0 + m00 + m11 + m22], -1),
        np.stack([1.0 + m00 - m11 - m22, R[..., 0, 1] + R[..., 1, 0], R[..., 0, 2] + R[..., 2, 0],
                  R[..., 2, 1] - R[..., 1, 2]], -1),
        np.stack([R[..., 0, 1] + R[..., 1, 0], 1.0 - m00 + m11 - m22, R[..., 1, 2] + R[..., 2, 1],
                  R[..., 0, 2] - R[..., 2, 0]], -1),
        np.stack([R[..., 0, 2] + R[..., 2, 0], R[..., 1, 2] + R[..., 2, 1], 1.0 - m00 - m11 + m22,
                  R[..., 1, 0] - R[..., 0, 1]], -1),
    ], 0)
    weight = np.stack([1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22,
                       1.0 - m00 - m11 + m22], 0)
    best = np.argmax(weight, 0)
    q = np.take_along_axis(candidates, best[None, ..., None], 0)[0]
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def continuous(q: np.ndarray) -> np.ndarray:
    """Flip signs along the first axis so consecutive quaternions never jump to the antipode."""
    q = q.copy()
    for f in range(1, len(q)):
        flip = np.einsum("...i,...i->...", q[f], q[f - 1]) < 0
        q[f][flip] *= -1
    return q


def default_colours(count: int) -> np.ndarray:
    """One muted colour per piece (linear RGB), the same palette the Blender importer uses."""
    import colorsys
    out = np.empty((count, 3))
    for i in range(count):
        rng = np.random.default_rng(1000 + i)
        out[i] = colorsys.hsv_to_rgb(rng.uniform(), rng.uniform(0.5, 0.75), rng.uniform(0.75, 0.95))
    return out


class _Buffer:
    def __init__(self):
        self.chunks, self.length, self.views, self.accessors = [], 0, [], []

    def add(self, array, kind, component=FLOAT, target=None, bounds=False) -> int:
        array = np.ascontiguousarray(array, dtype=np.float32 if component == FLOAT else np.uint32)
        raw = array.tobytes()
        view = {"buffer": 0, "byteOffset": self.length, "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        self.views.append(view)
        raw += b"\x00" * (-len(raw) % 4)
        self.chunks.append(raw)
        self.length += len(raw)
        accessor = {"bufferView": len(self.views) - 1, "componentType": component, "count": int(len(array)),
                    "type": kind}
        if bounds:
            flat = array.reshape(len(array), -1)
            accessor["min"], accessor["max"] = flat.min(0).tolist(), flat.max(0).tolist()
        self.accessors.append(accessor)
        return len(self.accessors) - 1


def write_glb(path, data, *, colours=None, camera=None, ground=None) -> Path:
    """Write the rollout `data` (the arrays of an exported .npz) as an animated .glb.

    colours  (B, 3) linear RGB per piece; default `default_colours`.
    camera   optional dict: `matrix` (4x4 world matrix, glTF camera looks down its -Z), `yfov` (radians),
             `aspect`, optional `znear`, `zfar`.
    ground   optional dict: `centre` (x, z), `half` (half side length), `y`, optional `colour`.
    """
    names = [str(n) for n in data["names"]]
    vb, faces = data["vertex_body"], data["faces"]
    face_body = vb[faces[:, 0]]
    frames, fps = len(data["p"]), float(data["fps"])
    rotation = continuous(quaternions(nearest_rotation(data["A"])))
    colours = default_colours(len(names)) if colours is None else np.asarray(colours)
    buffer = _Buffer()
    gltf = {"asset": {"version": "2.0", "generator": "rodeo.io.gltf"}, "scene": 0, "scenes": [{"nodes": []}],
            "nodes": [], "meshes": [], "materials": [], "animations": []}

    def add_mesh(name, triangles, colour, roughness):
        """triangles: (T, 3, 3) corner positions, counter-clockwise seen from outside."""
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        gltf["materials"].append({"name": name, "pbrMetallicRoughness": {
            "baseColorFactor": [*map(float, colour), 1.0], "metallicFactor": 0.0, "roughnessFactor": roughness}})
        gltf["meshes"].append({"name": name, "primitives": [{
            "attributes": {"POSITION": buffer.add(triangles.reshape(-1, 3), "VEC3", target=ARRAY_BUFFER, bounds=True),
                           "NORMAL": buffer.add(np.repeat(normal, 3, 0), "VEC3", target=ARRAY_BUFFER)},
            "material": len(gltf["materials"]) - 1}]})
        return len(gltf["meshes"]) - 1

    def add_node(node):
        gltf["nodes"].append(node)
        gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]) - 1)
        return len(gltf["nodes"]) - 1

    times = buffer.add(np.arange(frames) / fps, "SCALAR", bounds=True)
    samplers, channels = [], []
    for b, name in enumerate(names):
        local = data["rest_points"][faces[face_body == b]] - data["com_rest"][b]
        node = add_node({"name": name, "mesh": add_mesh(name, local, colours[b], 0.55),
                         "translation": data["p"][0, b].tolist(), "rotation": rotation[0, b].tolist()})
        for target, values, kind in (("translation", data["p"][:, b], "VEC3"), ("rotation", rotation[:, b], "VEC4")):
            samplers.append({"input": times, "output": buffer.add(values, kind), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": target}})
    gltf["animations"].append({"name": "Scene", "samplers": samplers, "channels": channels})

    if ground is not None:
        cx, cz = ground["centre"]
        h, y = float(ground["half"]), float(ground.get("y", 0.0))
        corners = np.array([[cx - h, y, cz - h], [cx - h, y, cz + h], [cx + h, y, cz + h], [cx + h, y, cz - h]])
        add_node({"name": "ground", "mesh": add_mesh("ground", corners[[[0, 1, 2], [0, 2, 3]]],
                                                     ground.get("colour", (0.62, 0.62, 0.60)), 0.9)})
    if camera is not None:
        gltf["cameras"] = [{"name": "camera", "type": "perspective", "perspective": {
            "yfov": float(camera["yfov"]), "aspectRatio": float(camera["aspect"]),
            "znear": float(camera.get("znear", 0.01)), "zfar": float(camera.get("zfar", 1000.0))}}]
        matrix = np.asarray(camera["matrix"], dtype=np.float64)
        add_node({"name": "camera", "camera": 0, "matrix": matrix.T.ravel().tolist()})   # column-major

    gltf["bufferViews"], gltf["accessors"] = buffer.views, buffer.accessors
    gltf["buffers"] = [{"byteLength": buffer.length}]
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary = b"".join(buffer.chunks)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(binary)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(binary), b"BIN\x00") + binary)
    return path


def read_glb(path):
    """(gltf dict, binary chunk) of a .glb; `accessor_array` reads typed arrays out of it."""
    raw = Path(path).read_bytes()
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2 or total != len(raw):
        raise ValueError(f"{path} is not a glTF 2.0 binary file")
    length, kind = struct.unpack_from("<I4s", raw, 12)
    if kind != b"JSON":
        raise ValueError("first chunk is not JSON")
    gltf = json.loads(raw[20:20 + length])
    start = 20 + length
    binary_length, kind = struct.unpack_from("<I4s", raw, start)
    if kind != b"BIN\x00":
        raise ValueError("second chunk is not BIN")
    return gltf, raw[start + 8:start + 8 + binary_length]


def accessor_array(gltf, binary, index) -> np.ndarray:
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    dtype = np.float32 if accessor["componentType"] == FLOAT else np.uint32
    array = np.frombuffer(binary, dtype=dtype, count=accessor["count"] * width,
                          offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0))
    return array.reshape(accessor["count"], width) if width > 1 else array
