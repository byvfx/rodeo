"""Phase 1.0: find where inter-body intersections enter NeDO's tet probe despite DAT.

Steps a probe scene one step at a time and counts intersecting triangle pairs after every step,
under different solver flags. At the first bad step it records which surface pairs intersect and
whether those primitives were in the contact snapshot DAT used.

    python experiments/phase1_dat_leak.py --scene stack5 --young 1e7 --iters 20 --steps 600 \
        --set cuda_graph=false reuse_contacts=true
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party" / "nedo"))


def parse_sets(items):
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="stack5")
    ap.add_argument("--young", type=float, default=1e7)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--set", nargs="*", help="solver overrides key=value")
    ap.add_argument("--physics", nargs="*", help="physics overrides key=value")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import torch
    from nedo.config import TetMaterial, inference_weights, load_checkpoint, load_config, resolve_device
    from nedo.model import TetModelBuilder
    from nedo.nn.network import LearnedOptimizer
    from nedo.solver.solver import Solver
    from nedo.state import Control, State
    import infer

    from rbdnedo import metrics as M
    from rbdnedo.solvers import nedo_tet

    cfg = yaml.safe_load((REPO / "configs" / "phase0_tet_probe.yaml").read_text())
    spec = cfg["scenes"][args.scene]
    plan = nedo_tet.write_plan(Path("/tmp") / "dat_leak_plan.yaml", scene_params=spec["params"], young=args.young,
                               iterations=args.iters, duration=spec["duration"], dt=cfg["dt"], base=cfg["base"])
    device = resolve_device()
    config = load_config(Path(plan["base_config"]))
    config = replace(config,
                     physics=replace(config.physics, **{**plan["physics"], **parse_sets(args.physics)}),
                     solver=replace(config.solver, **{**plan["solver"], **parse_sets(args.set)}))
    scene = nedo_tet._make_generator(infer.generated_scene)(plan, None, config.physics.dt, device)

    weights = inference_weights(load_checkpoint(REPO / cfg["weights"]))
    net = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    net.load_state_dict(weights["network"])
    model = TetModelBuilder(scene.rest, scene.tets).build(
        TetMaterial(**plan["material"]), config.physics, filter_rings=config.solver.filter_rings)
    solver = Solver(model, net, scene.body_faces, config=config.solver)

    faces = model.faces.cpu().numpy()
    face_body = scene.tet_components[model.face_tet_ids.cpu().numpy()]
    vertex_body = scene.components
    counter = M.IntersectionCounter(faces, face_body)

    state = State(scene.positions.clone(), scene.velocity.clone())
    ground = scene.body_at(0.0)
    history = []
    depth = []  # (step, max inter-body penetration mm, max ground penetration mm)
    first_bad = None
    for step in range(1, args.steps + 1):
        before = state.positions.clone()
        solver.step(state, Control(ground, ground, None, None), compute_energy=False)
        xs = state.positions.cpu().numpy()
        n = counter(xs)
        history.append(n)
        if step % 30 == 0 or step == args.steps:
            depth.append((step, float(M.penetration_depths(xs, faces, face_body, vertex_body).max() * 1000),
                          float(-xs[:, 1].min() * 1000)))
        if n and first_bad is None:
            first_bad = step
            report = diagnose(solver, model, before, state.positions, faces, face_body, vertex_body, config)
            report["step"] = step
            print(json.dumps(report, indent=1, default=float), flush=True)
    hist = np.array(history)
    summary = {
        "scene": args.scene, "young": args.young, "iters": args.iters, "steps": args.steps,
        "solver": {k: getattr(config.solver, k) for k in ("cuda_graph", "reuse_contacts", "dat", "query_radius",
                                                          "rest_exclusion_radius", "filter_rings", "dat_gamma")},
        "first_bad_step": first_bad, "max_intersections": int(hist.max()), "final": int(hist[-1]),
        "bad_steps": int((hist > 0).sum()),
        "max_body_penetration_mm": max(d[1] for d in depth),
        "final_body_penetration_mm": depth[-1][1],
        "max_ground_penetration_mm": max(d[2] for d in depth),
        "penetration_trace": depth[:: max(1, len(depth) // 10)],
    }
    print(json.dumps(summary), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a") as fh:
            fh.write(json.dumps(summary) + "\n")


def diagnose(solver, model, before, after, faces, face_body, vertex_body, config):
    """At the first intersecting step: how far did the involved vertices move, and were they close at the start?"""
    from rbdnedo import metrics as M

    x0 = before.cpu().numpy().astype(np.float64)
    x1 = after.cpu().numpy().astype(np.float64)
    move = np.linalg.norm(x1 - x0, axis=1)
    # Rebuild contact pairs at the step-start positions with NeDO's own detector (what DAT should see).
    snap = solver.detect(before)
    vt_v = snap.contacts.vertex_ids.cpu().numpy()
    vt_f = snap.contacts.face_ids.cpu().numpy()
    cross = vertex_body[vt_v] != face_body[vt_f]
    surf = np.unique(faces)
    return {
        "max_vertex_move_mm": float(move.max() * 1000),
        "max_surface_move_mm": float(move[surf].max() * 1000),
        "dat_radius_mm": float(solver.dat.radius * 1000) if solver.dat is not None else None,
        "vt_pairs_at_start": int(len(vt_v)), "cross_body_vt_pairs": int(cross.sum()),
        "ee_pairs_at_start": int(snap.contacts.edge_a.numel()),
        "min_y_mm": float(x1[:, 1].min() * 1000),
        "max_penetration_mm_before": float(M.penetration_depths(x0, faces, face_body, vertex_body).max() * 1000),
        "max_penetration_mm_after": float(M.penetration_depths(x1, faces, face_body, vertex_body).max() * 1000),
    }


if __name__ == "__main__":
    main()
