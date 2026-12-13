"""Random training scenes and packing of several scenes ("worlds") into one body set.

Worlds sit on a grid on the shared ground plane, far enough apart never to touch, so one `AbdProblem`
evaluates all of them in a single gradient call. Everything is seeded.
"""
from __future__ import annotations

import math

import numpy as np

from .pile import _drop_grid
from .primitives import Mesh, box, random_convex, random_rotation, refine, transform, yaw
from .voronoi import voronoi_box
from .wall import brick_wall

EDGE_FRACTION = 0.35      # triangle edge ≤ this fraction of a piece's size (≈ the benchmark's 0.035 m on 0.1 m boxes)
MIN_GAP = 0.0022          # start gaps just outside the 2 mm contact radius


def random_stack(rng: np.random.Generator, count: int | None = None, max_count: int = 20) -> tuple[list[Mesh], dict]:
    """Boxes of varying size stacked on the ground, with random yaw and small sideways offsets."""
    count = int(rng.integers(2, max_count + 1)) if count is None else count
    size = rng.uniform(0.06, 0.2)
    gap = rng.uniform(MIN_GAP, 0.004)
    yaw_max = rng.choice([0.0, 3.0, 15.0])
    shift = rng.choice([0.0, 0.03, 0.08]) * size
    meshes, y = [], 0.0
    for _ in range(count):
        ext = size * np.array([rng.uniform(0.8, 1.25), rng.uniform(0.5, 1.3), rng.uniform(0.8, 1.25)])
        rot = yaw(rng.uniform(-1, 1) * yaw_max) if yaw_max else None
        centre = [rng.uniform(-1, 1) * shift, y + gap + ext[1] / 2, rng.uniform(-1, 1) * shift]
        meshes.append(transform(box(ext, EDGE_FRACTION * size), rot, centre))
        y += gap + ext[1]
    return meshes, {"kind": "stack", "count": count}


def random_wall(rng: np.random.Generator) -> tuple[list[Mesh], dict]:
    rows, cols = int(rng.integers(2, 7)), int(rng.integers(2, 6))
    ly = rng.uniform(0.05, 0.12)
    brick = (ly * rng.uniform(1.6, 2.4), ly, ly * rng.uniform(0.8, 1.2))
    meshes, _ = brick_wall(rows, cols, brick, gap=rng.uniform(MIN_GAP, 0.004), max_edge=EDGE_FRACTION * ly)
    return meshes, {"kind": "wall", "rows": rows, "cols": cols}


def random_pile(rng: np.random.Generator, max_count: int = 30, max_layers: int = 3) -> tuple[list[Mesh], dict]:
    """Convex rubble (random hulls or Voronoi cells of a box) dropped from a low grid."""
    count = int(rng.integers(4, max_count + 1))
    layers = int(rng.integers(1, max_layers + 1))
    if rng.random() < 0.6:
        radius = rng.uniform(0.04, 0.09)
        pieces = [random_convex(rng, radius, max_edge=0.6 * radius) for _ in range(count)]
        kind = "hull_pile"
    else:
        extent = rng.uniform(0.2, 0.4)
        cells = voronoi_box(count, (extent,) * 3, int(rng.integers(1 << 30)))
        edge = 0.45 * extent / count ** (1 / 3)
        pieces = []
        for verts, faces in cells:
            v, f = refine(verts - verts.mean(0), faces, edge)
            pieces.append((v @ random_rotation(rng).T, f))
        kind = "voronoi_pile"
    meshes = _drop_grid(pieces, rng, layers=layers, pad=0.01, base_height=rng.uniform(0.004, 0.15))
    return meshes, {"kind": kind, "count": len(meshes)}


def random_drop(rng: np.random.Generator) -> tuple[list[Mesh], dict]:
    """One to three tilted boxes above the ground, side by side."""
    count = int(rng.integers(1, 4))
    meshes = []
    for i in range(count):
        size = rng.uniform(0.05, 0.2)
        ext = size * rng.uniform(0.6, 1.3, 3)
        v, f = transform(box(ext, EDGE_FRACTION * size), random_rotation(rng))
        v = v + [(i - (count - 1) / 2) * 0.5, rng.uniform(0.003, 0.4) - v[:, 1].min(), 0]
        meshes.append((v, f))
    return meshes, {"kind": "drop", "count": count}


GENERATORS = (("stack", 0.4, random_stack), ("wall", 0.15, random_wall), ("pile", 0.3, random_pile),
              ("drop", 0.15, random_drop))


def random_world(rng: np.random.Generator, *, stack_max: int = 20, pile_max: int = 30,
                 pile_layers_max: int = 3) -> tuple[list[Mesh], dict]:
    """One random scene. The size limits default to the first training runs' (same random stream)."""
    weights = np.array([w for _, w, _ in GENERATORS])
    name, _, make = GENERATORS[int(rng.choice(len(GENERATORS), p=weights / weights.sum()))]
    if name == "stack":
        return make(rng, max_count=stack_max)
    if name == "pile":
        return make(rng, max_count=pile_max, max_layers=pile_layers_max)
    return make(rng)


def pack_worlds(worlds: list[tuple[list[Mesh], dict]], spacing: float = 2.0) -> tuple[list[Mesh], np.ndarray, list[dict]]:
    """Lay worlds out on a centred square grid in x, z. Returns (meshes, world id per body, metas)."""
    side = math.ceil(math.sqrt(len(worlds)))
    meshes, world, metas = [], [], []
    for w, (parts, meta) in enumerate(worlds):
        gx, gz = divmod(w, side)
        offset = np.array([(gx - (side - 1) / 2) * spacing, 0.0, (gz - (side - 1) / 2) * spacing])
        centre = np.concatenate([v for v, _ in parts]).mean(0) * [1, 0, 1]
        first = len(meshes)
        meshes += [(np.asarray(v) + offset - centre, f) for v, f in parts]
        world += [w] * len(parts)
        metas.append({**meta, "world": w, "bodies": [first, len(meshes)]})
    return meshes, np.asarray(world, np.int64), metas
