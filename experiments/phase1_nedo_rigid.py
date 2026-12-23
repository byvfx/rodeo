"""Phase 1 side experiment: the NeDO authors' rigid optimizer (NeDORigid, newton-neural PR #8) on our benchmark scenes.

Runs in the newton-neural env (tools/wsl/setup_newton_neural.sh), not the NeDO env:

    tools/wsl/nn_py.sh experiments/phase1_nedo_rigid.py                      # everything in the config
    tools/wsl/nn_py.sh experiments/phase1_nedo_rigid.py --scenes stack5 --solvers nedo_world --iterations 10
    tools/wsl/nn_py.sh experiments/phase1_nedo_rigid.py --validate-probe      # does the probe change the rollout?
    tools/wsl/nn_py.sh experiments/phase1_nedo_rigid.py --summarize

What is compared. SolverNeDO is SolverVBD's step with the block solve of an iteration replaced by a network pass, on
Newton's plain quadratic penalty contact.
    nedo_world / nedo_artic   the learned iteration (packaged nedo_rigid.pt), two step-scale groupings, with a
                              residual probe: ||minus gradient of the step objective|| at every iterate and at the
                              final iterate, force and torque / length_scale combined, relative to g * ||m||_2 (the
                              normalisation of phase1_reference).
    avbd                      stock SolverVBD with its default augmented-Lagrangian contact: outcome and timing only
                              (a different objective, so no residual on the same scale).
A block-descent baseline on NeDO's own objective is not available: SolverVBD's plain-penalty branch
(rigid_compliant_alm=False, deprecated in Newton 1.8) throws a resting 5-stack apart in the first step, unmodified.
The scenes are the Phase 1 scenes as Newton shapes (boxes as box primitives, rubble as convex hulls), so contact
geometry and contact law differ from phase1_reference: compare outcomes and convergence trends, not raw numbers.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

try:
    import torch
except ImportError:                     # the Newton 1.9 env (tools/wsl/setup_newton19.sh) has no torch: AVBD only
    torch = None

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import newton  # noqa: E402
import warp as wp  # noqa: E402
from newton.solvers import SolverVBD  # noqa: E402
try:
    from newton_neural.nedo import NeDORigid, SolverNeDO  # noqa: E402
except ImportError:                     # not in the Newton 1.9 env: kind "nedo" is unavailable there
    NeDORigid = SolverNeDO = None

from rodeo import metrics as M  # noqa: E402
from rodeo.scenes import pile, stack, wall  # noqa: E402
from rodeo.scenes.primitives import box, transform, yaw  # noqa: E402

wp.config.quiet = True
G = 9.81


# ------------------------------------------------------------------------------------------------- scenes
def nn_stack(**_):
    """The PR's nedo_box_stack scene (five shrinking, turned boxes that fall onto each other), y-up."""
    meshes = []
    for i in range(5):
        side = 2 * (0.07 - 0.006 * i)
        m = transform(box([side, 0.1, side]), yaw(np.degrees(0.25 * i)), [0.012 * i, 0.07 + 0.125 * i, 0.008 * i])
        meshes.append(m)
    return meshes, {"kind": "stack", "top_body": 4, "size": 0.1}


SCENE_KINDS = {"drop": stack.box_drop, "stack": stack.box_stack, "wall": wall.brick_wall,
               "voronoi_pile": pile.voronoi_pile, "hull_pile": pile.hull_pile, "nn_stack": nn_stack}
BOX_KINDS = {"drop", "stack", "wall", "nn_stack"}


def box_pose(v: np.ndarray, centre: np.ndarray):
    """(R, half extents) of a box mesh given in world space; the mesh may be subdivided."""
    d = np.linalg.norm(v - centre, axis=1)
    corners = v[d > d.max() - 1e-7]
    assert len(corners) == 8, f"expected 8 box corners, found {len(corners)}"
    e = corners[1:] - corners[0]
    tol = 1e-8 * float((e * e).sum(1).max())
    for i, j, k in itertools.combinations(range(7), 3):
        if abs(e[i] @ e[j]) < tol and abs(e[i] @ e[k]) < tol and abs(e[j] @ e[k]) < tol:
            edges = np.stack([e[i], e[j], e[k]])
            break
    else:
        raise ValueError("no orthogonal edge triple: not a box")
    # canonical assignment: the edge most aligned with each world axis, so an unrotated box gets R = I
    order = [int(np.argmax(np.abs(edges[:, a]))) for a in range(3)]
    if sorted(order) != [0, 1, 2]:
        order = [0, 1, 2]
    edges = edges[order]
    edges = edges * np.sign([edges[a, a] if abs(edges[a, a]) > 1e-12 else 1.0 for a in range(3)])[:, None]
    half = np.linalg.norm(edges, axis=1) / 2
    R = (edges / (2 * half[:, None])).T
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    signs = np.array(list(itertools.product([-1, 1], repeat=3)))
    rebuilt = centre + (signs * half) @ R.T
    err = max(np.linalg.norm(corners - c, axis=1).min() for c in rebuilt)
    assert err < 1e-6, f"box reconstruction error {err}"
    return R, half


def build_model(meshes, kind: str, cfg: dict):
    """Newton model of the scene. Returns (model, geometry dict for metrics and export).

    Our scenes are y-up and by default so is the model. ``newton_up: z`` builds it in Newton's native z-up frame
    instead (newton = C @ ours; `poses` maps states back). That was a suspect for SolverVBD dropping the 20-stack
    and is ruled out: both frames collapse (EXPERIMENTS.md 2026-12-11, AVBD tuning).
    """
    up = cfg.get("newton_up", "y")
    C = np.eye(3) if up == "y" else np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y if up == "y" else newton.Axis.Z)
    sc = newton.ModelBuilder.ShapeConfig()
    for key, value in cfg["shape"].items():  # ke, kd, mu, margin; optionally gap (detection gap [m], Newton's
        setattr(sc, key, float(value))       # default is 0.1), mu_torsional, mu_rolling, kf, ...
    sc.density = float(cfg["density"])
    builder.add_ground_plane(cfg=sc)
    origins, rot0 = [], []
    for v, f in meshes:
        centre = np.asarray(trimesh.Trimesh(v, f, process=False).center_mass)
        if kind in BOX_KINDS:
            R, half = box_pose(v, centre)
            quat = Rotation.from_matrix(C @ R).as_quat()
            body = builder.add_body(xform=wp.transform(wp.vec3(*(C @ centre)), wp.quat(*quat)))
            builder.add_shape_box(body, hx=float(half[0]), hy=float(half[1]), hz=float(half[2]), cfg=sc)
        else:
            R = C.T  # body rotation is the identity in Newton's frame
            body = builder.add_body(xform=wp.transform(wp.vec3(*(C @ centre)), wp.quat_identity()))
            mesh = newton.Mesh(vertices=((v - centre) @ C.T).astype(np.float32), indices=f.ravel().astype(np.int32))
            builder.add_shape_convex_hull(body, mesh=mesh, cfg=sc)
        origins.append(centre)
        rot0.append(R)
    builder.color()
    model = builder.finalize()
    counts = [len(v) for v, _ in meshes]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    geo = {
        "rest_points": np.concatenate([v for v, _ in meshes]),
        "faces": np.concatenate([f + offsets[b] for b, (_, f) in enumerate(meshes)]),
        "vertex_body": np.concatenate([np.full(n, b) for b, n in enumerate(counts)]),
        "face_body": np.concatenate([np.full(len(f), b) for b, (_, f) in enumerate(meshes)]),
        "origin0": np.array(origins), "rot0": np.array(rot0), "C": C,
    }
    return model, geo


def poses(body_q: np.ndarray, geo: dict):
    """(p (B,3), A (B,3,3)) with world points x = p + A (x_rest - origin0)."""
    C = geo["C"]
    R = C.T @ Rotation.from_quat(body_q[:, 3:7]).as_matrix()
    return body_q[:, :3].astype(np.float64) @ C, R @ np.swapaxes(geo["rot0"], -1, -2)


def world_points(p, A, geo):
    vb = geo["vertex_body"]
    return p[vb] + np.einsum("nij,nj->ni", A[vb], geo["rest_points"] - geo["origin0"][vb])


# ------------------------------------------------------------------------------------------------ solvers
class ProbeNeDO(SolverNeDO or object):
    """SolverNeDO that records the squared norms of force and torque (minus the gradient of the step objective) at
    every iterate and at the final iterate."""

    def __init__(self, model, **kw):
        self.trace: list[torch.Tensor] = []
        self._probe_args = None
        super().__init__(model, **kw)

    def _evaluate_forces(self, state_in, state_out, control, contacts, dt):
        super()._evaluate_forces(state_in, state_out, control, contacts, dt)
        f, t = wp.to_torch(self.body_forces), wp.to_torch(self.body_torques)
        self.trace.append(torch.stack([f.square().sum(), t.square().sum()]))

    def _solve_rigid_body_iteration(self, state_in, state_out, control, contacts, dt):
        self._probe_args = (control, contacts)
        super()._solve_rigid_body_iteration(state_in, state_out, control, contacts, dt)

    def _finalize_rigid_bodies(self, state_in, state_out, dt):
        if self._probe_args is not None:
            self._evaluate_forces(state_in, state_out, *self._probe_args, dt)
        super()._finalize_rigid_bodies(state_in, state_out, dt)


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch is not None else wp.get_device("cuda:0").name


def seed_all(seed: int):
    if torch is not None:
        torch.manual_seed(seed)
    np.random.seed(seed)


def versions() -> dict:
    out = {"newton": newton.__version__, "warp": wp.__version__, "torch": getattr(torch, "__version__", None)}
    if NeDORigid is not None:
        out["newton_neural_commit"] = "64911417bcb9b3fcd5105087c52ba47da4ac3733"
    return out


def make_solver(spec: dict, model, iterations: int, *, probe: bool, **extra):
    pipeline = newton.CollisionPipeline(model, **spec.get("pipeline", {}))
    extra = {**spec.get("options", {}), **extra}
    kind = spec["kind"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        if kind == "nedo":
            if NeDORigid is None:
                raise RuntimeError("solver kind nedo needs the newton-neural env (tools/wsl/setup_newton_neural.sh)")
            opt = NeDORigid(scale_by=spec.get("scale_by"))
            if spec.get("precision"):
                extra = {**extra, "precision": spec["precision"]}
            cls, extra = (ProbeNeDO, {"compile": False, **extra}) if probe else (SolverNeDO, extra)
            return cls(model, collision_pipeline=pipeline, iterations=iterations, rigid_optimizer=opt, **extra)
        if kind == "vbd":
            return SolverVBD(model, collision_pipeline=pipeline, iterations=iterations, **extra)
    raise ValueError(kind)


def rollout(solver, model, dt: float, steps: int):
    """Uncaptured rollout. Returns (body_q (S+1,B,7), residual traces (S, iters+1, 2) or None, status)."""
    s0, s1, control = model.state(), model.state(), model.control()
    q = [s0.body_q.numpy().copy()]
    traces, status = [], "complete"
    for step in range(steps):
        s0.clear_forces()
        solver.step(s0, s1, control, None, dt)
        s0, s1 = s1, s0
        bq = s0.body_q.numpy().copy()
        if isinstance(solver, ProbeNeDO):
            traces.append(torch.stack(solver.trace).sqrt().cpu().numpy())
            solver.trace.clear()
        if not np.isfinite(bq).all():
            status = f"non-finite at step {step + 1}"
            break
        q.append(bq)
        if np.abs(bq[:, :3]).max() > 100.0:
            status = f"flew away at step {step + 1}"
            break
    return np.array(q), (np.array(traces) if traces else None), status


def time_stock(spec: dict, model, iterations: int, dt: float, steps: int):
    """ms/step of the stock solver replayed from a CUDA graph (the way the PR's examples step). Falls back to plain
    stepping when the capture fails. Returns (ms, how)."""
    solver = make_solver(spec, model, iterations, probe=False)
    s0, s1, control = model.state(), model.state(), model.control()

    def pair():
        s0.clear_forces()
        solver.step(s0, s1, control, None, dt)
        s1.clear_forces()
        solver.step(s1, s0, control, None, dt)

    pair()  # compiles and allocates
    reps = max(steps // 2 - 2, 1)
    try:
        with wp.ScopedCapture(device=model.device) as capture:
            pair()
        launch, how = (lambda: wp.capture_launch(capture.graph)), "cuda graph"
    except Exception as exc:  # noqa: BLE001
        launch, how = pair, f"no graph ({type(exc).__name__})"
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        launch()
    wp.synchronize()
    return 1000 * (time.perf_counter() - t0) / (2 * reps), how


# ------------------------------------------------------------------------------------------------ metrics
def rollout_metrics(q, traces, status, geo, meta, model, dt, cfg):
    frames = len(q)
    P, A = zip(*(poses(bq, geo) for bq in q))
    P, A = np.array(P), np.array(A)
    pen, miny = 0.0, np.inf
    for f in sorted(set(range(0, frames, 10)) | {frames - 1}):
        x = world_points(P[f], A[f], geo)
        pen = max(pen, float(M.penetration_depths(x, geo["faces"], geo["face_body"], geo["vertex_body"]).max()))
        miny = min(miny, float(x[:, 1].min()))
    speed = np.linalg.norm(P[1:] - P[:-1], axis=2) / dt
    tail = speed[-max(1, int(0.5 / dt)):] if len(speed) else speed
    disp = np.linalg.norm(P[-1] - P[0], axis=1)
    cos = np.clip((np.trace(A[-1], axis1=1, axis2=2) - 1) / 2, -1, 1)
    m = {
        "status": status, "steps_done": frames - 1,
        "penetration_mm_max": 1000 * pen, "min_y_mm": 1000 * miny,
        "creep_speed_max_last_0.5s": float(tail.max()) if len(tail) else None,
        "creep_speed_mean_last_0.5s": float(tail.mean()) if len(tail) else None,
        "max_displacement_mm": 1000 * float(disp.max()),
        "max_rotation_deg": float(np.degrees(np.arccos(cos)).max()),
    }
    top = meta.get("top_body")
    if top is not None:
        d = P[-1, top] - P[0, top]
        m["top_drift_xz_mm"] = 1000 * float(np.hypot(d[0], d[2]))
        m["top_drop_mm"] = -1000 * float(d[1])
    if meta.get("kind") in ("stack", "wall"):
        order_ok = bool((np.diff(P[-1, :, 1]) > -1e-3).all()) if meta["kind"] == "stack" else True
        m["standing"] = bool(order_ok and m["top_drift_xz_mm"] < 50.0 and m["max_rotation_deg"] < 10.0
                             and (meta["kind"] != "wall" or m["max_displacement_mm"] < 50.0))
    if traces is not None and len(traces):
        scale = G * float(np.linalg.norm(model.body_mass.numpy()))
        rel = np.sqrt(traces[..., 0] ** 2 + (traces[..., 1] / float(cfg["length_scale"])) ** 2) / scale  # (S, it+1)
        m.update({
            "residual_rel_median": float(np.median(rel[:, -1])), "residual_rel_max": float(rel[:, -1].max()),
            "residual_rel_start_median": float(np.median(rel[:, 0])),
            "residual_rel_median_last_0.5s": float(np.median(rel[-max(1, int(0.5 / dt)):, -1])),
            "residual_curve_median": np.median(rel, axis=0).tolist(),
            "residual_curve_median_last_0.5s": np.median(rel[-max(1, int(0.5 / dt)):], axis=0).tolist(),
            "force_scale": scale,
        })
    return m, P, A


def save_npz(path: Path, P, A, geo, dt, stride, meta):
    np.savez_compressed(
        path, names=np.array([f"piece{i}" for i in range(P.shape[1])]), p=P[::stride], A=A[::stride],
        com_rest=geo["origin0"], rest_points=geo["rest_points"], faces=geo["faces"], vertex_body=geo["vertex_body"],
        dt=dt * stride, fps=1.0 / (dt * stride), meta=np.array(repr(meta)))


# ------------------------------------------------------------------------------------------------- report
def summarize(out_root: Path):
    rows = ["| scene | bodies | solver | iters | status | standing | ms/step | residual start → end (median) | "
            "end, last 0.5 s | pen mm | creep m/s | top drift mm | top drop mm | max disp mm |",
            "|---|---:|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v, s: "–" if v is None else format(v, s)  # noqa: E731
    for mpath in sorted(out_root.glob("*/metrics.json")):
        rec = json.loads(mpath.read_text())
        for key, m in rec["rollouts"].items():
            solver, it = key.rsplit("_it", 1)
            if "steps_done" not in m:
                rows.append(f"| {rec['scene']} | {rec['bodies']} | {solver} | {it} | {m['status']} |" + " |" * 9)
                continue
            res = "–" if "residual_rel_median" not in m else \
                f"{m['residual_rel_start_median']:.1e} → {m['residual_rel_median']:.1e}"
            rows.append(
                f"| {rec['scene']} | {rec['bodies']} | {solver} | {it} | {m['status']} | "
                f"{'–' if 'standing' not in m else ('yes' if m['standing'] else 'NO')} | {fmt(m.get('ms_per_step'), '.2f')} | "
                f"{res} | {fmt(m.get('residual_rel_median_last_0.5s'), '.1e')} | {m['penetration_mm_max']:.3f} | "
                f"{m['creep_speed_max_last_0.5s']:.4f} | {fmt(m.get('top_drift_xz_mm'), '.2f')} | "
                f"{fmt(m.get('top_drop_mm'), '.2f')} | {m['max_displacement_mm']:.1f} |")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 4))
            for key, m in rec["rollouts"].items():
                if "residual_curve_median_last_0.5s" in m:
                    ax.semilogy(m["residual_curve_median_last_0.5s"], label=key,
                                ls="--" if key.startswith("gs") else "-")
            ax.set(xlabel="iteration", ylabel="‖∇E‖ / (g‖m‖), median over the last 0.5 s",
                   title=f"{rec['scene']} ({rec['bodies']} bodies)")
            ax.legend(fontsize=6, ncol=2)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(mpath.parent / "residual.png", dpi=120)
            plt.close(fig)
        except Exception as exc:  # noqa: BLE001
            print("plot failed:", exc)
    (out_root / "summary.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def validate_probe(cfg):
    """The probe adds one force evaluation per step; it must not change the rollout. stack5, uncompiled network."""
    spec = dict(cfg["scenes"]["stack5"])
    kind = spec.pop("kind")
    meshes, _ = SCENE_KINDS[kind](seed=cfg["seed"], **spec)
    out = {}
    for name, probe in (("probe", True), ("stock", False)):
        model, _ = build_model(meshes, kind, cfg)
        solver = make_solver(cfg["solvers"]["nedo_world"], model, 10, probe=probe, **({} if probe else {"compile": False}))
        out[name], _, status = rollout(solver, model, 1.0 / cfg["fps"], 120)
        print(name, status)
    diff = float(np.abs(out["probe"] - out["stock"]).max())
    print(f"max |body_q(probe) - body_q(stock SolverNeDO)| over 120 steps = {diff:.3e}")
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_nedo_rigid.yaml"))
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--solvers", default=None)
    ap.add_argument("--iterations", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--videos", default="", help="comma list of <solver>_it<N> keys to render as mp4")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--validate-probe", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_root = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    out_root.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(out_root)
        return
    if args.validate_probe:
        validate_probe(cfg)
        return
    scenes = args.scenes.split(",") if args.scenes else list(cfg["scenes"])
    solvers = args.solvers.split(",") if args.solvers else list(cfg["solvers"])
    iters = [int(i) for i in args.iterations.split(",")] if args.iterations else list(cfg["iterations"])
    videos = set(filter(None, args.videos.split(",")))
    seed_all(cfg["seed"])
    gpu = gpu_name()

    for scene in scenes:
        spec = dict(cfg["scenes"][scene])
        kind = spec.pop("kind")
        fps, steps = spec.pop("fps", cfg["fps"]), spec.pop("steps", cfg["steps"])
        dt = 1.0 / fps
        stride = max(1, round(fps / 60))
        if kind not in ("drop", "nn_stack"):
            spec.setdefault("seed", cfg["seed"])
        meshes, meta = SCENE_KINDS[kind](**spec)
        model, geo = build_model(meshes, kind, cfg)
        sdir = out_root / scene
        sdir.mkdir(exist_ok=True)
        mpath = sdir / "metrics.json"
        record = json.loads(mpath.read_text()) if mpath.exists() else {}
        record.update({"scene": scene, "bodies": int(model.body_count), "vertices": len(geo["rest_points"]),
                       "triangles": len(geo["faces"]), "dt": dt, "steps": steps, "gpu": gpu, "shape": cfg["shape"],
                       "seed": cfg["seed"], "newton_up": cfg.get("newton_up", "y"), "total_mass_kg": float(model.body_mass.numpy().sum()),
                       **versions()})
        record.setdefault("rollouts", {})
        print(f"=== {scene}: {model.body_count} bodies, {len(geo['faces'])} tris, dt 1/{fps}, {steps} steps", flush=True)
        for name in solvers:
            for it in iters:
                key = f"{name}_it{it}"
                try:
                    model, geo = build_model(meshes, kind, cfg)  # fresh model: solvers keep state on it
                    solver = make_solver(cfg["solvers"][name], model, it, probe=True)
                    t0 = time.perf_counter()
                    q, traces, status = rollout(solver, model, dt, steps)
                    m, P, A = rollout_metrics(q, traces, status, geo, meta, model, dt, cfg)
                    m["wall_seconds_probe"] = time.perf_counter() - t0
                    if not args.no_timing:
                        m["ms_per_step"], m["timing"] = time_stock(cfg["solvers"][name], build_model(meshes, kind, cfg)[0],
                                                                   it, dt, steps)
                        m["effective_fps"] = M.effective_fps(m["ms_per_step"], dt)
                except Exception as exc:  # noqa: BLE001  a crashed solver is a result
                    import traceback
                    traceback.print_exc()
                    record["rollouts"][key] = {"status": f"exception: {type(exc).__name__}: {exc}"[:300]}
                    mpath.write_text(json.dumps(record, indent=1))
                    continue
                m["settings"] = {**cfg["solvers"][name], "iterations": it}
                record["rollouts"][key] = m
                npz = sdir / f"{key}.npz"
                save_npz(npz, P, A, geo, dt, stride, {"scene": scene, "solver": key})
                if key in videos:
                    try:
                        from rodeo.io.render import render_npz
                        render_npz(npz, title=f"{scene} / {key}  ({status})")
                    except Exception as exc:  # noqa: BLE001
                        print("  render failed:", exc)
                res = f"{m['residual_rel_start_median']:.1e}->{m['residual_rel_median']:.1e}" \
                    if "residual_rel_median" in m else "-"
                print(f"  {key:18s} {status:24s} res={res} pen={m['penetration_mm_max']:.3f}mm "
                      f"creep={m['creep_speed_max_last_0.5s']:.4f} disp={m['max_displacement_mm']:.1f}mm "
                      f"standing={m.get('standing', '-')} ms={m.get('ms_per_step', float('nan')):.2f}", flush=True)
                mpath.write_text(json.dumps(record, indent=1))
    summarize(out_root)


if __name__ == "__main__":
    main()
