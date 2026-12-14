"""Hard and soft constraints as parameter choices of the anchor energy (`anchor.ConstraintSet`).

Both are set per constraint from the two bodies it joins, through their reduced mass μ = m_a m_b / (m_a + m_b)
and reduced inertia J (same rule on the mean principal inertia); a world anchor or a static body counts as
infinitely heavy, so μ = m_a and J = I_a.

Hard (Houdini: "a constraint relationship that must always be satisfied"): a penalty stiff against the inertia
of the step, k = factor · μ / h², 2 k_rot = factor · J / h². A load F leaves an error F / k: for one body's
weight, g h² / factor (0.7 µm at factor 1000, h = 1/120 s). It is not an exact constraint; the factor is the
accuracy knob and the conditioning cost.

Soft (Houdini's Bullet Soft Constraint: stiffness "equivalent to the frequency of a spring", damping ratio 1
"just enough damping to prevent oscillation", parameters "not mass-dependent"): with ω = 2π · frequency,
k = μ ω², c = 2 ζ μ ω, and for rotation 2 k_rot = J ω_a², 2 c_rot = 2 ζ_a J ω_a. The frequency is exact for
an anchor at the centre of mass; an offset anchor couples the two parts.

`kind` is Houdini's `constraint_type`: "position", "rotation" or "all".
"""
from __future__ import annotations

import math

import numpy as np

KINDS = ("position", "rotation", "all")


def mass_and_inertia(bodies) -> tuple[np.ndarray, np.ndarray]:
    """Mass (B,) and mean principal inertia (B,) of each body; inf for static bodies."""
    m4 = bodies.m4.detach().cpu().numpy().astype(np.float64)
    mass = m4[:, 0, 0].copy()
    inertia = 2.0 / 3.0 * np.trace(m4[:, 1:, 1:], axis1=1, axis2=2)     # I = tr(S) 1 − S, S = ∫ρ x̄ x̄ᵀ
    static = bodies.static.cpu().numpy()
    mass[static], inertia[static] = np.inf, np.inf
    return mass, inertia


def reduced(values: np.ndarray, a, b) -> np.ndarray:
    """v_a v_b / (v_a + v_b) per constraint; b = −1 (world) and infinite values count as infinitely heavy."""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    va = values[a]
    vb = np.where(b >= 0, values[np.maximum(b, 0)], np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 1.0 / (1.0 / va + 1.0 / vb)
    if not np.isfinite(out).all() or (out <= 0).any():
        raise ValueError("a constraint joins two immovable bodies")
    return out


def _parts(kind):
    if kind not in KINDS:
        raise ValueError(f"constraint kind {kind!r}: expected one of {KINDS}")
    return kind in ("position", "all"), kind in ("rotation", "all")


def hard(mass, inertia, a, b, dt: float, *, kind: str = "all", factor: float = 1.0e3) -> dict:
    """Per-constraint `stiffness` and `rot_stiffness` of hard constraints."""
    position, rotation = _parts(kind)
    scale = factor / dt ** 2
    return {"stiffness": reduced(mass, a, b) * scale * position,
            "rot_stiffness": 0.5 * reduced(inertia, a, b) * scale * rotation}


def soft(mass, inertia, a, b, *, frequency: float, damping_ratio: float = 0.0, angular_frequency: float | None = None,
         angular_damping_ratio: float | None = None, kind: str = "all") -> dict:
    """Per-constraint `stiffness`, `damping`, `rot_stiffness`, `rot_damping` of soft constraints.
    The angular values default to the linear ones (Houdini: "Override Angular Stiffness and Damping Ratio" off)."""
    position, rotation = _parts(kind)
    w = 2.0 * math.pi * frequency
    wa = w if angular_frequency is None else 2.0 * math.pi * angular_frequency
    za = damping_ratio if angular_damping_ratio is None else angular_damping_ratio
    mu, j = reduced(mass, a, b), reduced(inertia, a, b)
    return {"stiffness": mu * w ** 2 * position, "damping": 2.0 * damping_ratio * mu * w * position,
            "rot_stiffness": 0.5 * j * wa ** 2 * rotation, "rot_damping": za * j * wa * rotation}


def joint(mass, inertia, a, b, dt: float, *, factor: float = 1.0e3, frequency: float | None = None,
          damping_ratio: float = 0.0, angular_frequency: float | None = None,
          angular_damping_ratio: float | None = None) -> dict:
    """Per-joint `lin_stiffness`, `lin_damping`, `ang_stiffness`, `ang_damping` of the limits of a cone twist
    or slider (`joint.JointSet`). Hard by default (factor · μ / h², factor · J / h²); a frequency makes that
    part soft, as "Enable Soft Constraint" does in Houdini (k = μ ω², c = 2 ζ μ ω; J for the angular part).
    The angular part follows the position part unless `angular_frequency` is given."""
    mu, j = reduced(mass, a, b), reduced(inertia, a, b)

    def part(m, f, zeta):
        if f is None:
            return m * factor / dt ** 2, 0.0 * m
        w = 2.0 * math.pi * f
        return m * w ** 2, 2.0 * zeta * m * w

    k_lin, c_lin = part(mu, frequency, damping_ratio)
    k_ang, c_ang = part(j, frequency if angular_frequency is None else angular_frequency,
                        damping_ratio if angular_damping_ratio is None else angular_damping_ratio)
    return {"lin_stiffness": k_lin, "lin_damping": c_lin, "ang_stiffness": k_ang, "ang_damping": c_ang}


def motor(inertia, a, b, *, frequency: float, damping_ratio: float = 1.0) -> dict:
    """`motor_stiffness` J ω² and `motor_damping` 2 ζ J ω of a joint's motor (Houdini: Target Angular
    Stiffness as a frequency, Target Angular Damping Ratio)."""
    j, w = reduced(inertia, a, b), 2.0 * math.pi * frequency
    return {"motor_stiffness": j * w ** 2, "motor_damping": 2.0 * damping_ratio * j * w}


def axes(mass, inertia, a, b, dt: float, *, springs: dict | None = None, motors: dict | None = None) -> dict:
    """Per-axis `spring_stiffness`, `spring_damping`, `spring_rest`, `target_velocity` ((K,6): axes 0–2 along
    the joint frame's x, y, z, axes 3–5 about them) of `joint.JointSet`.

    `springs[axis] = {frequency, damping_ratio=0, rest=0}`: k = m ω², c = 2 ζ m ω with m the reduced mass
    (linear axes) or inertia (angular axes), or `{stiffness, damping=0, rest=0}` directly, as Bullet's spring
    joints take them. `motors[axis] = {velocity, factor=100}`: a drive to that velocity [m/s, rad/s] of
    strength c = factor · m / h (added to the axis damping; it reaches the target velocity within about
    1/factor of a step's change, whatever the load: there is no maximum force)."""
    mu, j = reduced(mass, a, b), reduced(inertia, a, b)
    k = len(mu)
    out = {key: np.zeros((k, 6)) for key in ("spring_stiffness", "spring_damping", "spring_rest", "target_velocity")}
    for axis, s in (springs or {}).items():
        axis, s = int(axis), dict(s)
        m = mu if axis < 3 else j
        if "frequency" in s:
            w = 2.0 * math.pi * float(s.pop("frequency"))
            stiffness, damping = m * w ** 2, 2.0 * float(s.pop("damping_ratio", 0.0)) * m * w
        else:
            stiffness, damping = float(s.pop("stiffness")) + 0 * m, float(s.pop("damping", 0.0)) + 0 * m
        out["spring_stiffness"][:, axis], out["spring_damping"][:, axis] = stiffness, damping
        out["spring_rest"][:, axis] = float(s.pop("rest", 0.0))
        if s:
            raise ValueError(f"unknown spring options {sorted(s)}")
    for axis, d in (motors or {}).items():
        axis, d = int(axis), dict(d)
        m = mu if axis < 3 else j
        out["target_velocity"][:, axis] = float(d.pop("velocity"))
        out["spring_damping"][:, axis] += float(d.pop("factor", 100.0)) * m / dt
        if d:
            raise ValueError(f"unknown motor options {sorted(d)}")
    return out


def gear(inertia, a, b, dt: float, *, factor: float = 1.0e3) -> dict:
    """`stiffness` of a hard gear (`gear.GearSet`): factor · J / h², J the reduced inertia of the two bodies."""
    return {"stiffness": reduced(inertia, a, b) * factor / dt ** 2}
