"""Keys of a force field (`rodeo.constraints.field`), with numpy alone so Houdini's Python can load this file too.

A key holds from `start` [s] on and is reached over `ramp` seconds with a smoothstep from the key before it (or from
no field before the first key). Its target is

    lift   each piece's own starting centre, raised by `height` + `jitter` × u (u in [0, 1)), moved sideways to a
           random point of a horizontal disc of radius `scatter`, and shifted by `offset`
    point  `centre` plus a random point of a ball of radius `spread`
    scale  each piece's own starting centre scaled about `centre` by `scale` (a number or one per axis): below 1 the
           whole crushes in and keeps its layout, above 1 it is drawn out; with `twist` [degrees per m] it is also
           wrung round `twist_axis` through `centre`, each piece turned by twist × its starting height along the axis;
           then with `turn` [degrees] the whole is turned round `turn_axis` through `centre` (a lean, about the edge
           it tips over)
    off    no field (`drag` still applies)

`wraps` (with lift or point): parts wound round a circle instead, each a dict with `part` (its name), `axis` (3,),
`radius`, `angle` [degrees, where its middle goes], `along` [m along the axis from `centre`] and `pitch` [m along the
axis per turn]: the pieces of a cut part (by `seed_names`, in the order of the numbers ending their names) go to points
of the circle a segment's length apart, so the magnet bends the part into a band round `centre` (a part not cut goes
to the point at `angle`).

Each piece draws its random numbers from (seed, the CRC-32 of its name, the key's index), so a piece gets the same
target whatever order the pieces come in, in RODEO and in Houdini.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass

import numpy as np

UP = 1  # y-up


@dataclass
class FieldKey:
    start: float                      # [s]
    target: str = "off"               # off | lift | point | scale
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
    scale: tuple = (1.0, 1.0, 1.0)    # scale: one factor, or one per axis
    twist: float = 0.0                # scale [degrees per m along twist_axis]
    twist_axis: tuple = (0.0, 1.0, 0.0)
    turn: float = 0.0                 # scale [degrees about turn_axis]
    turn_axis: tuple = (1.0, 0.0, 0.0)
    wraps: tuple = ()                 # lift, point: parts wound round circles (see the module's docstring)

    def __post_init__(self):
        for name in ("start", "ramp", "omega", "max_accel", "drag", "height", "jitter", "scatter", "spread", "twist", "turn"):
            setattr(self, name, float(getattr(self, name)))         # YAML reads 1e3 as a string
        self.offset, self.centre = tuple(map(float, self.offset)), tuple(map(float, self.centre))
        self.scale = tuple(float(x) for x in np.broadcast_to(np.asarray(self.scale, float), 3))
        if self.target is False:            # YAML 1.1 reads a bare `off` as false
            self.target = "off"
        if self.target not in ("off", "lift", "point", "scale"):
            raise ValueError(f"field key target {self.target!r}: off, lift, point or scale")
        for name in ("twist", "turn"):
            axis = np.asarray(getattr(self, name + "_axis"), float)
            if getattr(self, name) and (self.target != "scale" or np.linalg.norm(axis) == 0):
                raise ValueError(f"field key {name}: only with target scale, about a nonzero {name}_axis")
            setattr(self, name + "_axis", tuple(axis / max(np.linalg.norm(axis), 1e-300)))
        if self.ramp < 0 or self.omega < 0 or self.max_accel <= 0 or self.drag < 0:
            raise ValueError("field key: ramp, omega and drag must be ≥ 0 and max_accel > 0")
        wraps = []
        for w in self.wraps or ():
            w = {"angle": 0.0, "along": 0.0, "pitch": 0.0, **w}
            axis = np.asarray(w["axis"], float)
            if np.linalg.norm(axis) == 0 or float(w["radius"]) <= 0 or self.target == "off":
                raise ValueError(f"field key wrap {w}: a nonzero axis, a radius > 0, and a target other than off")
            wraps.append({"part": str(w["part"]), "axis": tuple(axis / np.linalg.norm(axis)), "radius": float(w["radius"]),
                          "angle": float(w["angle"]), "along": float(w["along"]), "pitch": float(w["pitch"])})
        self.wraps = tuple(wraps)


def keys_from(spec) -> list:
    """FieldKeys from FieldKeys or dicts of their fields, sorted by start."""
    return sorted((k if isinstance(k, FieldKey) else FieldKey(**k) for k in spec), key=lambda k: k.start)


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def rotated(v, axis, degrees: float):
    """v (3,) turned by `degrees` about the unit `axis` (Rodrigues)."""
    k, a = np.asarray(axis, float), np.radians(degrees)
    return v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * float(k @ v) * (1 - np.cos(a))


def target(key: FieldKey, index: int, name: str, start, seed: int = 0):
    """Target (3,) of the piece `name` whose centre starts at `start` (3,), for key number `index`; None for `off`."""
    if key.target == "off":
        return None
    if key.target == "scale":
        rel = np.asarray(start, float) - np.asarray(key.centre)
        out = np.asarray(key.scale) * rel
        if key.twist:                   # turned about the axis by twist × height along it
            out = rotated(out, key.twist_axis, key.twist * float(rel @ np.asarray(key.twist_axis)))
        if key.turn:
            out = rotated(out, key.turn_axis, key.turn)
        return np.asarray(key.centre) + out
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


def seed_names(names, group: str | None = None) -> list:
    """The names the random numbers come from: each name with the regex `group` taken off its end (None: as they
    are), so the pieces of one cut part ("Ledger_012_s0", "Ledger_012_s1" with group "_s\\d+$") share them: they
    rise together and are pulled to the same point."""
    if not group:
        return [str(n) for n in names]
    pattern = re.compile(f"(?:{group})$")
    return [pattern.sub("", str(n)) for n in names]


def wound(key, wrap, starts):
    """Targets (n,3) on `wrap`'s circle for the n pieces of one part starting at `starts` (n,3), in segment order: a
    segment's length (the mean distance of neighbouring starts) apart along the circle, the middle at `angle`, running
    round it the way the part lies (first to last segment), so that it does not have to turn end for end."""
    axis = np.asarray(wrap["axis"])
    e1 = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    n = len(starts)
    step = np.linalg.norm(np.diff(starts, axis=0), axis=1).mean() if n > 1 else 0.0
    theta = np.radians(wrap["angle"]) + (np.arange(n) + 0.5 - n / 2) * step / wrap["radius"]
    centre = np.asarray(key.centre) + wrap["along"] * axis
    out = (centre + wrap["radius"] * (np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2)
           + (wrap["pitch"] * theta / (2 * np.pi))[:, None] * axis)
    if n > 1 and (out[-1] - out[0]) @ (starts[-1] - starts[0]) < 0:
        out = out[::-1]
    return out


def targets(keys, names, starts, seed: int = 0, group: str | None = None) -> list:
    """One (N,3) array per key (None for `off`) for the pieces `names` starting at `starts` (N,3); `group`: see
    `seed_names` (the pieces of a cut part share their random numbers, and a wrap winds them in order)."""
    starts = np.asarray(starts, float)
    seeded = seed_names(names, group)
    out = []
    for i, key in enumerate(keys):
        if key.target == "off":
            out.append(None)
            continue
        rows = np.array([target(key, i, n, s, seed) for n, s in zip(seeded, starts)]).reshape(-1, 3)
        for wrap in key.wraps:
            mine = [j for j, n in enumerate(seeded) if n == wrap["part"]]
            if not mine:
                raise ValueError(f"field key wrap: no piece of {wrap['part']!r}")
            order = sorted(mine, key=lambda j: int((re.findall(r"\d+", str(names[j])[len(wrap["part"]):]) or ["0"])[-1]))
            rows[order] = wound(key, wrap, starts[order])
        out.append(rows)
    return out
