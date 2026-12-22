"""Phase 4: why does a step of the concrete tube stall? Runs the tube and, from a given step on, reports every truncation that
blocks a moving piece (fraction < 1e-3): which rule blocked it (NeDO's division planes or the ground plane), the piece's nearest
bodies, and for each vertex that may not move at all, its vertex-face contact pairs with their distance to the face's plane.

    tools/wsl/py.sh experiments/phase4_tube_stall_debug.py <steps> <from_step> [key=value,key=value]

Settings as `--set` takes them, on configs/phase4_tube.yaml; e.g. `45 42 glue.strength_per_area=3e6,glue.stiffness_per_area=3e10`.
Logs of 2026-12-21 (with a scratch version of this script): results/2026-12-21_phase4_tube_post/debug/why*.log."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments"), str(REPO / "tools/houdini")]
import torch  # noqa: E402
import yaml  # noqa: E402
from phase1_reference import make_solver  # noqa: E402
from solve_scene import build, contact_stiffness, glued_gap, override  # noqa: E402
from rodeo.contact.nedo_bridge import ContactParams  # noqa: E402
from rodeo.io.scene import load_scene  # noqa: E402
from rodeo.solvers.problem import AbdParams, AbdProblem  # noqa: E402
from rodeo.solvers.simulate import simulate  # noqa: E402

steps, start = int(sys.argv[1]), int(sys.argv[2])
sets = sys.argv[3] if len(sys.argv) > 3 else ""
cfg = yaml.safe_load((REPO / "configs/phase4_tube.yaml").read_text())
override(cfg, [s for s in sets.split(",") if s])
bodies, q0, v0, cs, *_ = build(load_scene(REPO / "results/2026-12-20_phase4_tube/scene_v003.npz"), cfg)
cfg["contact"]["stiffness"] = contact_stiffness(bodies, cfg)
p = AbdParams(dt=1 / float(cfg["fps"]), gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]), lagged_friction=True,
              glued_gap=glued_gap(cfg), contact=ContactParams(**{k: float(v) for k, v in cfg["contact"].items()}, ground_y=0.0))
pr = AbdProblem(bodies, q0, p, cs)
solve, kw, _ = make_solver(dict(cfg["solvers"][cfg.get("solver", "newton")]), pr, cfg)
print("stiffness", cfg["contact"]["stiffness"], "radius", cfg["contact"]["radius"], "glued gap", p.glued_gap,
      "static bodies", int(bodies.static.sum()), "of", bodies.num_bodies, flush=True)
state = {"step": 0, "calls": 0}
real = pr.truncate
vb = bodies.vertex_body.long()


def glued(a, b):
    return bool((cs.active & (((cs.body_a == a) & (cs.body_b == b)) | ((cs.body_a == b) & (cs.body_b == a)))).any())


def spy(q, d):
    r = real(q, d)
    if state["step"] < start:
        return r
    state["calls"] += 1
    blocked = torch.nonzero(~bodies.static & (r.alpha < 1e-3)).flatten()
    if len(blocked) == 0 or state["calls"] > 400:
        return r
    x, dx = bodies.positions(q).float(), bodies.displacements(d * pr.free).float()
    proj = pr.bridge.dat.project(pr.snapshot, (x + dx).contiguous(), x)
    frac = ((proj.positions - x) * dx).sum(1) / (dx * dx).sum(1).clamp_min(1e-30)
    gamma, gap, down = pr.bridge.dat.gamma, x[:, 1].clamp_min(0), (-dx[:, 1]).clamp_min(0)
    ground = torch.where(down > gamma * gap, gamma * gap / down.clamp_min(1e-30), torch.ones_like(down))
    c, faces = pr.snapshot.contacts, pr.bridge.faces_i32.long()
    for b in blocked[:4].tolist():
        v = vb == b
        print("   step %d call %d body %d alpha %.1e | division planes %.1e, ground %.1e | lowest y %.0f mm | |dx| max %.1f mm"
              % (state["step"], state["calls"], b, float(r.alpha[b]), float(frac[v].clamp(0, 1).min()), float(ground[v].min()),
                 1e3 * float(x[v, 1].min()), 1e3 * float(dx[v].norm(dim=1).max())), flush=True)
        near = sorted((float(torch.cdist(x[v], x[vb == o]).min()), o) for o in range(bodies.num_bodies) if o != b)
        print("      nearest bodies by vertex distance (mm, body, static, glued):",
              [("%.2f" % (1e3 * dd), o, bool(bodies.static[o]), glued(b, o)) for dd, o in near[:4]], flush=True)
        for z in torch.nonzero(v & (frac <= 1e-6)).flatten()[:3].tolist():
            m = c.vertex_ids.long() == z
            tri = x[faces[c.face_ids.long()[m]]]
            n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-30)
            print("      vertex %d may not move: vertex-face pairs with bodies %s, distance to the face plane %s mm"
                  % (z, sorted(set(vb[faces[c.face_ids.long()[m], 0]].tolist())),
                     ["%.3f" % (1e3 * float(t)) for t in ((x[z] - tri[:, 0]) * n).sum(1)[:6]]), flush=True)
    return r


pr.truncate = spy


def on_step(step, q, log):
    print("step %3d it %3d %-10s res %.1e -> %.1e" % (step, len(log.residual) - 1, log.status,
                                                     log.residual[0] / pr.force_scale, log.residual[-1] / pr.force_scale), flush=True)
    state["step"], state["calls"] = step + 1, 0


simulate(pr, q0, steps, solve, v0=v0, keep_logs_every=0, on_step=on_step, **kw)
