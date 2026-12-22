"""Solve a scene file from Houdini and write the rollout Houdini reads back (runs in the solver's environment).

    tools/wsl/py.sh tools/houdini/solve_scene.py <scene.npz> <rollout.npz> [--config configs/phase4_houdini.yaml]
        [--frames N] [--solver newton|hybrid] [--set glue.strength_per_area=1e4 ...] [--deterministic] [--stop-on-eof]

Writes the rollout (`rodeo.io.export.save_rollout`, one stored frame per scene frame, pieces named as in the
scene) and `<rollout>.json` with the run's metrics. Exit code 1 when the run does not complete; the steps done are
still written. With --stop-on-eof the run stops when its standard input closes: that is how Houdini cancels it, and
a run whose Houdini is gone stops too.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))

from phase1_reference import make_solver, rollout_metrics  # noqa: E402
from rodeo.abd.bodies import AffineBodies  # noqa: E402
from rodeo.abd.energy_orth import orth_residual  # noqa: E402
from rodeo.constraints.field import FieldSet
from rodeo.constraints.weld import WeldSet
from rodeo.constraints.switch import Release, Switches  # noqa: E402
from rodeo.contact.nedo_bridge import ContactParams  # noqa: E402
from rodeo.io import scene as S  # noqa: E402
from rodeo.io.export import save_rollout  # noqa: E402
from rodeo.scenes.fracture import build_constraints  # noqa: E402
from rodeo.scenes.primitives import refine  # noqa: E402
from rodeo.solvers.common import set_deterministic  # noqa: E402
from rodeo.solvers.problem import AbdParams, AbdProblem  # noqa: E402
from rodeo.solvers.simulate import simulate  # noqa: E402


def override(cfg: dict, items) -> None:
    for item in items or ():
        key, value = item.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for part in path:
            node = node.setdefault(part, {})
        value = yaml.safe_load(value)
        if isinstance(value, str):
            try:
                value = float(value)           # YAML reads 1e-06 (no decimal point) as a string
            except ValueError:
                pass
        node[last] = value


def stop_on_eof(fd: int) -> threading.Event:
    """An event that is set once the pipe `fd` closes. (Read unbuffered: a thread still waiting inside sys.stdin
    would hold its lock and crash Python on exit.)"""
    stopped = threading.Event()

    def wait():
        while os.read(fd, 1024):
            pass
        stopped.set()

    threading.Thread(target=wait, daemon=True).start()
    return stopped


def build(scene: dict, cfg: dict):
    """(bodies, q0, v0, constraint set or None, switches or None, {constraint: count} not read, steps per frame)
    from a scene and the bridge settings."""
    substeps = float(cfg["fps"]) / float(scene["fps"])
    if abs(substeps - round(substeps)) > 1e-6 or substeps < 1:
        raise ValueError(f"the scene's {float(scene['fps'])} fps does not divide the solver's {cfg['fps']} steps per second")
    meshes = []
    for name, moves, (v, f) in zip(scene["names"], scene["active"] != 0, S.piece_meshes(scene)):
        if not len(f):
            raise ValueError(f"{name} has no triangles")
        try:
            v, f = S.inset(v, f, float(cfg.get("inset") or 0.0))
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from None
        # a piece that never moves stays as it comes: the moving pieces sample it, and a 9 m floor would get 200,000 triangles
        meshes.append(refine(v, f, cfg.get("max_edge") if moves else None))
    bodies, q0 = AffineBodies.from_meshes(meshes, density=[float(d) for d in scene["density"]],
                                          static=scene["active"] == 0, device="cuda", dtype=torch.float64)
    if float(bodies.volume.min()) <= 0:
        raise ValueError("a piece has no volume, or its faces point inward")
    v0 = torch.zeros_like(q0)
    v0[:, 0] = torch.as_tensor(scene["v"], dtype=q0.dtype, device=q0.device)
    w = torch.as_tensor(scene["w"], dtype=q0.dtype, device=q0.device)
    v0[:, 1:] = torch.linalg.cross(w[:, None, :], q0[:, 1:], dim=2)       # dA/dt = [ω]× A
    glue = {k: float(v) for k, v in (cfg.get("glue") or {}).items()}
    houdini = bool(cfg.get("houdini_glue", False))
    plan = S.read_constraints(scene, bodies, glue or None, houdini=houdini)
    cs = build_constraints(q0, plan["arrays"]) if plan["arrays"] else None
    switches = None
    if cs is not None:
        cs.impact_rule = "houdini" if houdini else "split"
        cs.propagation_iterations = plan["iterations"]
        if plan["switches"] is not None:
            switches = Switches().link(cs, plan["switches"][0], cs, plan["switches"][1])
    return bodies, q0, v0, cs, switches, plan["ignored"], int(round(substeps))


def contact_stiffness(bodies, cfg: dict) -> float:
    """The set stiffness, raised where needed so that one contact point can carry `contact_ceiling` times the weight of
    all moving pieces. The contact force has a largest value, stiffness · radius; a point asked for more is pressed
    flat, the gap closes, and nothing near it can move any more."""
    contact, ceiling = cfg["contact"], float(cfg.get("contact_ceiling") or 0.0)
    weight = float(bodies.mass[~bodies.static].sum()) * float(cfg["gravity"])
    return max(float(contact["stiffness"]), ceiling * weight / float(contact["radius"]))


def glued_gap(cfg: dict) -> float:
    """`AbdParams.glued_gap` for this config. With `glued_contact: false`, two glued pieces are not checked for contact
    with each other while their glue breaks before it closes the gap they start at down to the contact radius
    (2 × inset − radius). Absent or true: every pair is checked, as before 2026-12-21."""
    if cfg.get("glued_contact", True):
        return 0.0
    return max(2.0 * float(cfg.get("inset") or 0.0) - float(cfg["contact"]["radius"]), 0.0)


def make_field(cfg, bodies, q0, dt, names):
    """`rodeo.constraints.field.FieldSet` from the config's `field` section (None without one): `keys`, a list of
    `FieldKey` fields; every free piece is in the field; per-piece random heights and points from `seed` (default:
    the config's); `group`, a regex: pieces whose names differ only by it at their ends share those (the segments of a
    cut part, `rodeo.constraints.field_keys.seed_names`)."""
    spec = cfg.get("field")
    if not spec or not spec.get("keys"):
        return None
    return FieldSet.build(bodies, q0, spec["keys"], dt, names=names, group=spec.get("group"),
                          seed=int(spec.get("seed", cfg["seed"])))


def make_weld(cfg, dt):
    """`rodeo.constraints.weld.WeldSet` from the config's `weld` section (None without one): at `at` [s], the
    pieces that touch are glued where they touch (`area`, `stiffness_per_area`, `strength_per_area`; default: the
    glue's stiffness per area, unbreakable)."""
    spec = cfg.get("weld")
    if not spec:
        return None
    glue = cfg.get("glue", {})
    return WeldSet(at=float(spec["at"]), h=dt, area=float(spec.get("area", 0.01)),
                   stiffness_per_area=float(spec.get("stiffness_per_area", glue.get("stiffness_per_area", 2.0e8))),
                   strength_per_area=float(spec.get("strength_per_area", "inf")))


def make_release(cfg, dt, scene, cs):
    """`rodeo.constraints.switch.Release`s from the config's `release` section, one spec or a list ([] without one):
    at `at` [s], every
    active constraint whose two pieces both match `pieces` (a regex on the names) is switched off, and its successor
    (a Soft constraint, say) takes over; with `within` (a regex), only those whose two names are the same with it taken
    off (joints inside one cut part: within "_s\\d+")."""
    specs = cfg.get("release") or []
    if cs is None:
        return []
    return [one_release(spec, dt, scene, cs) for spec in ([specs] if isinstance(specs, dict) else specs)]


def one_release(spec, dt, scene, cs):
    names = [str(n) for n in scene["names"]]
    pattern = re.compile(spec["pieces"])
    match = torch.tensor([bool(pattern.fullmatch(n)) for n in names], device=cs.active.device)
    a, b = cs.body_a.long(), cs.body_b.long()
    on = cs.active & (b >= 0) & match[a] & match[b.clamp(min=0)]
    if spec.get("within"):
        cut = re.compile("(?:%s)$" % spec["within"])
        part = {n: k for k, n in enumerate(sorted({cut.sub("", n) for n in names}))}
        owner = torch.tensor([part[cut.sub("", n)] for n in names], device=cs.active.device)
        on &= owner[a] == owner[b.clamp(min=0)]
    rows = torch.nonzero(on).flatten()
    if not len(rows):
        raise ValueError(f"release: no active constraint between two pieces matching {spec['pieces']!r}")
    print(f"{len(rows)} constraints released at {float(spec['at'])} s", flush=True)
    return Release(cs, rows, at=float(spec["at"]), h=dt)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("rollout")
    ap.add_argument("--config", default=str(REPO / "configs/phase4_houdini.yaml"))
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--solver", default=None)
    ap.add_argument("--set", action="append", default=[], help="override a setting: key.sub=value")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--stop-on-eof", action="store_true", help="stop when standard input closes")
    args = ap.parse_args(argv)
    stopped = stop_on_eof(sys.stdin.fileno()) if args.stop_on_eof else threading.Event()
    cfg = yaml.safe_load(Path(args.config).read_text())
    override(cfg, args.set)
    if args.frames is not None:
        cfg["frames"] = args.frames
    name = args.solver or cfg["solver"]
    set_deterministic(args.deterministic)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    scene = S.load_scene(args.scene)
    bodies, q0, v0, cs, switches, ignored, substeps = build(scene, cfg)
    dt = 1.0 / float(cfg["fps"])
    cfg["contact"]["stiffness"] = contact_stiffness(bodies, cfg)
    contact = ContactParams(**{k: float(v) for k, v in cfg["contact"].items()},
                            ground_y=None if cfg.get("ground") is None else float(cfg["ground"]))
    params = AbdParams(dt=dt, gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]),
                       lagged_friction=bool(cfg["lagged_friction"]), contact=contact, glued_gap=glued_gap(cfg))
    field = make_field(cfg, bodies, q0, dt, [str(n) for n in scene["names"]])
    problem = AbdProblem(bodies, q0, params, cs, switches=switches, field=field, weld=make_weld(cfg, dt),
                         release=make_release(cfg, dt, scene, cs))
    solve, kw, _ = make_solver(dict(cfg["solvers"][name]), problem, cfg)
    steps = int(cfg["frames"]) * substeps
    print(f"{bodies.num_bodies} pieces, {len(bodies.faces)} triangles, {len(cs) if cs is not None else 0} constraints, "
          f"{steps} steps ({substeps} per frame), solver {name}, contact stiffness {contact.stiffness:.2g}", flush=True)
    if switches is not None:
        print(f"{len(switches)} glue constraints hand over to Soft constraints when they break", flush=True)
    if ignored:
        print(f"not read (glue and Soft are): {ignored}", flush=True)

    def stop_if(q):
        if stopped.is_set():
            return "stopped by the user"
        if float(orth_residual(q).max()) > 5.0:
            return "deformed (orth > 5)"
        if float(q[:, 0].abs().max()) > 1000.0:
            return "flew away"
        return None

    broken_per_frame = [0]

    def on_step(step, q, log):
        if (step + 1) % substeps == 0:
            broken_per_frame.append(int(problem.counters.get("broken", 0)))
            print(f"frame {(step + 1) // substeps}/{cfg['frames']} ({broken_per_frame[-1]} broken)", flush=True)

    out = simulate(problem, q0, steps, solve, v0=v0, keep_logs_every=0, on_step=on_step, stop_if=stop_if, **kw)
    names = [str(n) for n in scene["names"]]
    save_rollout(args.rollout, bodies, out.q, dt, stride=substeps, names=names,
                 meta={"scene": str(args.scene), "solver": name})
    m = rollout_metrics(bodies, out, dt, {}, problem)
    m.update({"pieces": bodies.num_bodies, "triangles": int(len(bodies.faces)),
              "constraints": len(cs) if cs is not None else 0,
              "constraints_ignored": ignored,
              "broken": int(problem.counters.get("broken", 0)), "switched": int(problem.counters.get("switched", 0)), "welded": int(problem.counters.get("welded", 0)), "timed_breaks": int(problem.counters.get("timed_breaks", 0)), "broken_per_frame": broken_per_frame, "dt": dt, "steps": steps, "substeps": substeps,
              "solver": name, "gpu": torch.cuda.get_device_name(0), "seed": cfg["seed"],
              "deterministic": args.deterministic, "settings": cfg})
    Path(str(args.rollout) + ".json").write_text(json.dumps(m, indent=1, default=str))
    print(f"{out.status}: {m['ms_per_step_mean'] or 0:.0f} ms/step, {m['iterations_mean'] or 0:.1f} iterations, "
          f"{len(out.unconverged)} of {m['steps_done']} steps not converged, penetration {m['penetration_mm_max']:.3f} mm, broken {m['broken']}", flush=True)
    return 0 if out.status == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
