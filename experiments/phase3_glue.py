"""Phase 3, first step: glue and spring constraints with the reference solvers.

    python experiments/phase3_glue.py [--scenes a,b] [--solvers x,y] [--no-video] [--steps N]

Per scene and solver: the rollout (npz + mp4), the usual rollout metrics, and the constraint record: how many
constraints broke at which step, and the largest force and anchor distance among the intact ones.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase1_reference import make_solver, rollout_metrics  # noqa: E402
from rodeo.abd.bodies import AffineBodies  # noqa: E402
from rodeo.abd.energy_orth import orth_residual  # noqa: E402
from rodeo.contact.nedo_bridge import ContactParams  # noqa: E402
from rodeo.io.export import save_rollout  # noqa: E402
from rodeo.scenes import fracture  # noqa: E402
from rodeo.solvers.common import set_deterministic  # noqa: E402
from rodeo.solvers.problem import AbdParams, AbdProblem  # noqa: E402
from rodeo.solvers.simulate import simulate  # noqa: E402

SCENE_KINDS = {"glued_wall": fracture.glued_wall, "spring_rig": fracture.spring_rig,
               "hard_chain": fracture.hard_chain, "soft_beam": fracture.soft_beam,
               "cone_chain": fracture.cone_chain, "slider_rig": fracture.slider_rig,
               "joint_gallery": fracture.joint_gallery,
               "gear_train": fracture.gear_train,
               "breaking_beam": fracture.breaking_beam, "glued_glass": fracture.glued_glass,
               "loaded_slab": fracture.loaded_slab, "rammed_wall": fracture.rammed_wall}


def plot_constraints(record, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, m in record["rollouts"].items():
        c = m.get("constraints")
        if not c:
            continue
        t = np.arange(1, len(c["active"]) + 1) * record["dt"]
        axes[0].plot(t, c["active"], label=name)
        axes[1].plot(t, np.array(c["distance_max_mm"]), label=name)
    axes[0].set(xlabel="time [s]", ylabel="intact constraints", title=record["scene"])
    axes[1].set(xlabel="time [s]", ylabel="largest anchor distance, intact [mm]", yscale="log")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase3_glue.yaml"))
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--solvers", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="override the config's seed")
    ap.add_argument("--deterministic", action="store_true",
                    help="bit-identical repeated runs (slower); see rodeo.solvers.common.set_deterministic")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.steps is not None:
        cfg["steps"] = args.steps
    out_root = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    out_root.mkdir(parents=True, exist_ok=True)
    scenes = args.scenes.split(",") if args.scenes else list(cfg["scenes"])
    solvers = args.solvers.split(",") if args.solvers else list(cfg["solvers"])
    dt = 1.0 / cfg["fps"]
    set_deterministic(args.deterministic)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    gpu = torch.cuda.get_device_name(0)
    rows, joint_rows = [], []

    for scene in scenes:
        spec = cfg["scenes"][scene]
        meshes, meta = SCENE_KINDS[spec["kind"]](seed=cfg["seed"], **spec.get("args", {}))
        bodies, q0 = AffineBodies.from_meshes(meshes, density=meta.get("density", float(cfg["density"])),
                                              static=meta.get("static"),
                                              device="cuda", dtype=torch.float64)
        v0 = torch.zeros_like(q0)
        if "velocity" in meta:
            v0[:, 0] = torch.as_tensor(meta["velocity"], dtype=q0.dtype, device=q0.device)
        if "spin" in meta:                  # angular velocity ω per body: dA/dt = [ω]× A
            w = torch.as_tensor(meta["spin"], dtype=q0.dtype, device=q0.device)
            v0[:, 1:] = torch.linalg.cross(w[:, None, :], q0[:, 1:], dim=2)
        params = AbdParams(dt=dt, gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]),
                           lagged_friction=bool(cfg["lagged_friction"]),
                           contact=ContactParams(**{k: float(v) for k, v in cfg["contact"].items()}))
        sdir = out_root / scene
        sdir.mkdir(exist_ok=True)
        mpath = sdir / "metrics.json"
        record = json.loads(mpath.read_text()) if mpath.exists() else {}
        count = len(fracture.make_constraints(q0, meta, spec["constraints"], bodies, dt) or ())
        joint_count = len(fracture.make_joints(q0, meta, spec["constraints"], bodies, dt) or ())
        record.update({"scene": scene, "bodies": bodies.num_bodies, "vertices": len(bodies.xbar),
                       "triangles": len(bodies.faces), "constraints": count, "joints": joint_count, "dt": dt, "steps": cfg["steps"],
                       "gpu": gpu, "contact": cfg["contact"], "kappa": float(cfg["kappa"]), "seed": cfg["seed"], "deterministic": args.deterministic,
                       "constraint_parameters": spec["constraints"]})
        record.setdefault("rollouts", {})
        print(f"=== {scene}: {bodies.num_bodies} bodies, {len(bodies.faces)} tris, {count} constraints, {joint_count} joints", flush=True)

        def stop_if(q):
            if float(orth_residual(q).max()) > 5.0:
                return "deformed (orth > 5)"
            if float(q[:, 0].abs().max()) > 100.0:
                return "flew away"
            return None

        for name in solvers:
            cs = fracture.make_constraints(q0, meta, spec["constraints"], bodies, dt)
            js = fracture.make_joints(q0, meta, spec["constraints"], bodies, dt)
            gs = fracture.make_gears(q0, meta, spec["constraints"], bodies, dt)
            sw = fracture.make_switches(meta, cs, js)
            an = fracture.make_animation(q0, meta, bodies, dt)
            sspec = dict(cfg["solvers"][name])
            growth = sspec.pop("query_growth", None)      # a contact setting, compared here like a solver
            sparams = params if growth is None else replace(
                params, contact=replace(params.contact, query_growth=float(growth)))
            problem = AbdProblem(bodies, q0, sparams, cs, js, fracture.no_collide(meta, spec["constraints"]), gears=gs, switches=sw,
                                 animation=an)
            solve, kw, _ = make_solver(sspec, problem, cfg)
            series = {"active": [], "force_max": [], "distance_max_mm": []}
            active_frames = [cs.active.cpu().numpy().copy()] if cs is not None else []
            jseries = {"position_error_mm": [], "angle_excess_deg": [], "swing_max_deg": [], "twist_max_deg": [],
                       "offset_max_m": [], "active": []}

            gear_error = []
            anim = {"error_mm": [], "speed": []}       # animated bodies: distance from the key, speed of the first one

            def on_step(step, q, log):
                if an is not None:
                    anim["error_mm"].append(float(an.error(q).max()) * 1e3)
                    anim["speed"].append(float(((q - problem.q_start)[an.body[0], 0] / dt).norm()))
                if cs is not None and cs.wants_impact:
                    series.setdefault("impact_max", []).append(float(cs.feedback["impact"].max()))
                if gs is not None:      # gears: how far the two angles are from their ratio
                    gs.update(q)
                    gear_error.append(float(torch.rad2deg(gs.feedback["error"].abs().max())))
                if js is not None:      # joints: how far outside their limits, and how far they have moved
                    js.update(q)
                    fb = js.feedback
                    jseries["position_error_mm"].append(float(fb["distance"].max()) * 1e3)
                    jseries["angle_excess_deg"].append(float(torch.rad2deg(fb["angle"]).max()))
                    jseries["swing_max_deg"].append(float(torch.rad2deg(fb["swing"]).max()))
                    jseries["twist_max_deg"].append(float(torch.rad2deg(fb["twist"].abs()).max()))
                    jseries["offset_max_m"].append(float(fb["offset"].abs().max()))
                    jseries["active"].append(int(js.active.sum()))
                if cs is None:
                    series["active"].append(0), series["force_max"].append(0.0), series["distance_max_mm"].append(0.0)
                    return
                # called after the step and its breaks: measure the constraints still intact
                d, _, _, _ = cs._state(q)
                r = d.norm(dim=1)
                on = cs.active
                force = (cs.stiffness * (r - cs.rest_length).abs())[on]
                series["active"].append(int(on.sum()))
                series["force_max"].append(float(force.max()) if len(force) else 0.0)
                series["distance_max_mm"].append(float((r - cs.rest_length).abs()[on].max()) * 1e3 if len(force) else 0.0)
                active_frames.append(on.cpu().numpy().copy())

            t0 = time.perf_counter()
            try:
                out = simulate(problem, q0, cfg["steps"], solve, v0=v0, keep_logs_every=0, stop_if=stop_if,
                               on_step=on_step, **kw)
                m = rollout_metrics(bodies, out, dt, meta, problem)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                record["rollouts"][name] = {"status": f"exception: {type(exc).__name__}: {exc}"[:300]}
                mpath.write_text(json.dumps(record, indent=1))
                continue
            m["wall_seconds"] = time.perf_counter() - t0
            m["settings"] = cfg["solvers"][name]
            if js is not None:
                m["joints"] = jseries
            if sw is not None:
                m["switches"] = {"links": len(sw), "switched": problem.counters.get("switched", 0),
                                 "joints_active_end": int(js.active.sum()) if js is not None else 0}
            if an is not None:
                m["animation"] = {**anim, "released": problem.counters.get("released", 0)}
            if gs is not None:
                m["gears"] = {"count": len(gs), "error_deg": gear_error}
            m["constraints"] = {**series, "broken_total": count - (int(cs.active.sum()) if cs is not None else 0),
                                "first_break_step": next((i for i, a in enumerate(series["active"]) if a < count), None)}
            record["rollouts"][name] = m
            npz = save_rollout(sdir / f"{name}.npz", bodies, out.q, dt, stride=cfg["save_stride"],
                               meta={"scene": scene, "solver": name})
            if cs is not None:
                np.savez_compressed(sdir / f"{name}_constraints.npz", body_a=cs.body_a.cpu().numpy(),
                                    body_b=cs.body_b.cpu().numpy(), ua=cs.ua.cpu().numpy(), ub=cs.ub.cpu().numpy(),
                                    world=cs.world.cpu().numpy(), active=np.array(active_frames))
            if not args.no_video:
                from rodeo.io.render import render_npz
                render_npz(npz, title=f"{scene} / {name}  ({m['status']})")
            c = m["constraints"]
            print(f"  {name:8s} {m['status']:24s} ms/step={m['ms_per_step_mean']:.1f} iters={m['iterations_mean']:.1f} "
                  f"res={m['residual_rel_median']:.1e} pen={m['penetration_mm_max']:.3f}mm orth={m['orth_max']:.1e} "
                  f"broken={c['broken_total']}/{count} first={c['first_break_step']} "
                  f"dist_max={max(c['distance_max_mm'] or [0]):.3f}mm", flush=True)
            if an is not None:
                k = min(int(an.release[0]), len(anim["speed"]) - 1)
                print(f"           animated: off its keys by at most {max(anim['error_mm']):.3f} mm, {m['animation']['released']} released; "
                      f"speed on its last animated step {anim['speed'][k - 1]:.3f} m/s, on the next {anim['speed'][min(k, len(anim['speed']) - 1)]:.3f}", flush=True)
            if "impact_max" in series:
                print(f"           impact: largest on a bond {max(series['impact_max']):.3f} N·s", flush=True)
            if sw is not None:
                print(f"           switches: {m['switches']['switched']} of {len(sw)} links fired, "
                      f"{m['switches']['joints_active_end']} joints active at the end", flush=True)
            if gs is not None:
                print(f"           gears: {len(gs)}, angle mismatch max {max(gear_error):.4f} deg (end {gear_error[-1]:.4f})",
                      flush=True)
            if js is not None:
                print(f"           joints: position error max {max(jseries['position_error_mm']):.3f} mm, angle past "
                      f"limit max {max(jseries['angle_excess_deg']):.2f} deg (end {jseries['angle_excess_deg'][-1]:.2f}), "
                      f"swing max {max(jseries['swing_max_deg']):.1f} deg, twist max {max(jseries['twist_max_deg']):.1f} deg",
                      flush=True)
            mpath.write_text(json.dumps(record, indent=1))
        # the summary lists every rollout on record, including ones from earlier runs
        for name, m in record["rollouts"].items():
            if "constraints" not in m:
                rows.append(f"| {scene} | {bodies.num_bodies} | {len(bodies.faces)} | {count} | {name} | {m['status']} |"
                            + " |" * 8)
                continue
            c = m["constraints"]
            rows.append(f"| {scene} | {bodies.num_bodies} | {len(bodies.faces)} | {count} | {name} | {m['status']} | "
                        f"{m['ms_per_step_mean']:.1f} | {m['iterations_mean']:.1f} | {m['residual_rel_median']:.1e} | "
                        f"{m['penetration_mm_max']:.3f} | {m['orth_max']:.1e} | {c['broken_total']} | "
                        f"{c['first_break_step']} | {max(c['distance_max_mm'] or [0]):.3f} |")
            if "joints" in m:
                j = m["joints"]
                joint_rows.append(f"| {scene} | {record.get('joints', 0)} | {name} | {max(j['position_error_mm']):.3f} | "
                                  f"{max(j['angle_excess_deg']):.2f} | {j['angle_excess_deg'][-1]:.2f} | "
                                  f"{max(j['swing_max_deg']):.1f} | {max(j['twist_max_deg']):.1f} | {max(j['offset_max_m']):.3f} |")
        plot_constraints(record, sdir / "constraints.png")

    head = ("| scene | bodies | tris | constraints | solver | status | ms/step | iters | residual (median) | pen mm | "
            "orth max | broken | first break step | max anchor distance mm |\n|---|---:|---:|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|\n")
    text = head + "\n".join(rows) + "\n"
    if joint_rows:
        text += ("\n| scene | joints | solver | position error max mm | angle past limit max deg | at the end deg | "
                 "swing max deg | twist max deg | offset max m |\n|---|---:|---|---:|---:|---:|---:|---:|---:|\n"
                 + "\n".join(joint_rows) + "\n")
    (out_root / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
