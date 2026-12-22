"""Keys of a force field (`rodeo.constraints.field`), with numpy alone so Houdini's Python can load this file too.

A key holds from `start` [s] on and is reached over `ramp` seconds with a smoothstep from the key before it (or from
no field before the first key). Its target is

    lift   each piece's own starting centre, raised by `height` + `jitter` × u (u in [0, 1)), moved sideways to a
           random point of a horizontal disc of radius `scatter`, and shifted by `offset`
    point  `centre` plus a random point of a ball of radius `spread`
    off    no field (`drag` still applies)

Each piece draws its random numbers from (seed, the CRC-32 of its name, the key's index), so a piece gets the same
target whatever order the pieces come in, in RODEO and in Houdini.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

UP = 1  # y-up


@dataclass
class FieldKey:
    start: float                      # [s]
    target: str = "off"               # off | lift | point
    ramp: float = 0.0                 # [s]
    omega: float = 4.0                # [rad/s]: k = ω²
    max_accel: float = float("inf")   # [m/s²]
    drag: float = 0.0                 # [1/s]
    height: float = 0.0               # lift [m]
    jitter: float = 0.0               # lift [m]
    scatter: float = 0.0              # lift [m]
    offset: tuple = (0.0, 0.0, 0.0)   # lift [m]
    centre: tuple = (0.0, 0.0, 0.0)   # point [m]
    spread: float = 0.0               # point [m]

    def __post_init__(self):
        for name in ("start", "ramp", "omega", "max_accel", "drag", "height", "jitter", "scatter", "spread"):
            setattr(self, name, float(getattr(self, name)))         # YAML reads 1e3 as a string
        self.offset, self.centre = tuple(map(float, self.offset)), tuple(map(float, self.centre))
        if self.target is False:            # YAML 1.1 reads a bare `off` as false
            self.target = "off"
        if self.target not in ("off", "lift", "point"):
            raise ValueError(f"field key target {self.target!r}: off, lift or point")
        if self.ramp < 0 or self.omega < 0 or self.max_accel <= 0 or self.drag < 0:
            raise ValueError("field key: ramp, omega and drag must be ≥ 0 and max_accel > 0")


def keys_from(spec) -> list:
    """FieldKeys from FieldKeys or dicts of their fields, sorted by start."""
    return sorted((k if isinstance(k, FieldKey) else FieldKey(**k) for k in spec), key=lambda k: k.start)


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def target(key: FieldKey, index: int, name: str, start, seed: int = 0):
    """Target (3,) of the piece `name` whose centre starts at `start` (3,), for key number `index`; None for `off`."""
    if key.target == "off":
        return None
    rng = np.random.default_rng([int(seed), zlib.crc32(str(name).encode()), int(index)])
    if key.target == "lift":
        u, r, a = rng.random(3)
        out = np.asarray(start, float) + np.asarray(key.offset)
        out[UP] += key.height + key.jitter * u
        side = [i for i in range(3) if i != UP]
        out[side] += key.scatter * np.sqrt(r) * np.array([np.cos(2 * np.pi * a), np.sin(2 * np.pi * a)])
        return out
    d = rng.normal(size=3)
    d *= rng.random() ** (1 / 3) / max(np.linalg.norm(d), 1e-12)
    return np.asarray(key.centre) + key.spread * d


def targets(keys, names, starts, seed: int = 0) -> list:
    """One (N,3) array per key (None for `off`) for the pieces `names` starting at `starts` (N,3)."""
    out = []
    for i, key in enumerate(keys):
        rows = [target(key, i, n, s, seed) for n, s in zip(names, np.asarray(starts, float))]
        out.append(None if key.target == "off" else np.array(rows).reshape(-1, 3))
    return out
