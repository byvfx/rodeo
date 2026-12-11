"""Box stacks and single drops (resting-contact benchmarks)."""
from __future__ import annotations

import numpy as np

from .primitives import Mesh, box, transform, yaw


def box_stack(count=5, size=0.1, gap=0.0025, yaw_jitter_deg=0.0, max_edge=0.035, seed=0) -> tuple[list[Mesh], dict]:
    """`count` cubes stacked on the ground (top of ground at y = 0) with `gap` between neighbours."""
    rng = np.random.default_rng(seed)
    base = box([size] * 3, max_edge)
    meshes = []
    for i in range(count):
        rot = yaw(rng.uniform(-1, 1) * yaw_jitter_deg) if yaw_jitter_deg else None
        meshes.append(transform(base, rot, [0, gap + size / 2 + i * (size + gap), 0]))
    meta = {"kind": "stack", "top_body": count - 1, "rest_top_height": size / 2 + (count - 1) * size, "size": size}
    return meshes, meta


def box_drop(size=0.1, height=0.3, tilt_deg=(20.0, 0.0, 35.0), max_edge=0.035) -> tuple[list[Mesh], dict]:
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_euler("xyz", tilt_deg, degrees=True).as_matrix()
    v, f = transform(box([size] * 3, max_edge), rot)
    v = v + [0, height - v[:, 1].min(), 0]
    return [(v, f)], {"kind": "drop", "top_body": 0, "rest_top_height": size / 2, "size": size}
