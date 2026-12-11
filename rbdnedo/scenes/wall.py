"""A running-bond brick wall (many simultaneous resting contacts; the Phase 3 fracture target)."""
from __future__ import annotations

import numpy as np

from .primitives import Mesh, box, transform


def brick_wall(rows=6, cols=6, brick=(0.2, 0.1, 0.1), gap=0.0025, max_edge=0.04, seed=0) -> tuple[list[Mesh], dict]:
    """Bricks of size (length x, height y, depth z); odd rows are shifted by half a brick."""
    lx, ly, lz = brick
    full = box([lx, ly, lz], max_edge)
    half = box([lx / 2 - gap / 2, ly, lz], max_edge)
    meshes = []
    width = cols * (lx + gap)
    for r in range(rows):
        y = gap + ly / 2 + r * (ly + gap)
        if r % 2 == 0:
            for c in range(cols):
                meshes.append(transform(full, None, [-width / 2 + (c + 0.5) * (lx + gap), y, 0]))
        else:
            meshes.append(transform(half, None, [-width / 2 + (lx / 2 - gap / 2) / 2, y, 0]))
            for c in range(cols - 1):
                meshes.append(transform(full, None, [-width / 2 + (c + 1) * (lx + gap), y, 0]))
            meshes.append(transform(half, None, [width / 2 - gap - (lx / 2 - gap / 2) / 2, y, 0]))
    return meshes, {"kind": "wall", "top_body": len(meshes) - 1, "rows": rows, "cols": cols}
