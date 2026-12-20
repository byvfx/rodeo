"""Phase 4: capture the steps that Newton finds hard in the hard contact scenes, and replay them one at a time.

    python experiments/phase4_stall_debug.py capture <run folder> <scene> [--setup "rodeo half step"] [--frame 54] [--seconds 60]
    python experiments/phase4_stall_debug.py replay <steps.pt> [--worst 3] [--trace] [--set contact.query_radius=0.02 ...]

`capture` restarts a run of experiments/phase4_hard_contacts.py at a stored frame (velocities from the frame before),
steps on for --seconds and saves every step's start state with its iteration count. `replay` solves saved steps again,
with any setting changed, and says how each ended.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "tools" / "houdini"))

from phase1_reference import make_solver  # noqa: E402
from solve_scene import build, override  # noqa: E402
from rodeo.contact.nedo_bridge import ContactParams  # noqa: E402
from rodeo.contact.pair_geometry import closest_point_edge_edge, closest_point_triangle  # noqa: E402
from rodeo.io.scene import load_scene  # noqa: E402
from rodeo.solvers.problem import AbdParams, AbdProblem  # noqa: E402


def settings(kind, setup, changes):
    hard = yaml.safe_load((REPO / "configs/phase4_hard_contacts.yaml").read_text())
    cfg = yaml.safe_load((REPO / "configs/phase4_houdini.yaml").read_text())
    cfg.update(inset=0, max_edge=hard["scenes"][kind]["max_edge"])
    cfg.update(hard.get("rodeo_setups", {}).get(kind, {}).get(setup.removeprefix("rodeo").strip(), {}))
    override(cfg, changes)
    return cfg


def make(scene, cfg):
    bodies, q0, v0, _, substeps = build(scene, cfg)
    contact = ContactParams(**{k: float(v) for k, v in cfg["contact"].items()}, ground_y=float(cfg["ground"]))
    problem = AbdProblem(bodies, q0, AbdParams(dt=1.0 / float(cfg["fps"]), gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]),
                                               lagged_friction=bool(cfg["lagged_friction"]), contact=contact))
    solve, kw, _ = make_solver(dict(cfg["solvers"]["newton"]), problem, cfg)
    return problem, q0, v0, substeps, (lambda q: solve(problem, q, **kw))


def describe(problem, log, seconds):
    a, s = np.array(log.alpha_min[1:]), np.array(log.line_search[1:])
    n = len(a)
    c = problem.counters
    return (f"{n:4d} iterations {seconds:6.1f} s {log.status:10s} residual {log.relative[-1]:.1e} | cut below 0.1: {int((a < 0.1).sum()):3d}, "
            f"below 1: {int((a < 1).sum()):3d} | line search below 1: {int((s < 1).sum()):3d}, smallest {s.min() if n else 1:.1e} | "
            f"per iteration: {c['value'] / max(n, 1):.1f} energies, {c['gradient'] / max(n, 1):.1f} gradients, {c['detect'] / max(n, 1):.1f} detections")


def run_step(problem, solve, q, v):
    for k in ("gradient", "value", "hessian", "detect"):
        problem.counters[k] = 0
    t0 = time.perf_counter()
    problem.begin_step(q, v)
    q_new, log = solve(q)
    return q_new, log, time.perf_counter() - t0


def pair_distance(problem, x):
    """Distance of every detected pair, vertex-triangle pairs first."""
    c, faces, edges = problem.snapshot.contacts, problem.bridge.model.faces.long(), problem.bridge.model.edges.long()
    x = x.double()
    v = x[torch.cat([c.vertex_ids.long()[:, None], faces[c.face_ids.long()]], 1)]
    bary = closest_point_triangle(v[:, 0], v[:, 1], v[:, 2], v[:, 3])
    e = x[torch.cat([edges[c.edge_a.long()], edges[c.edge_b.long()]], 1)]
    s, t = closest_point_edge_edge(e[:, 0], e[:, 1], e[:, 2], e[:, 3])
    return torch.cat([(v[:, 0] - (bary[:, :, None] * v[:, 1:]).sum(1)).norm(dim=1),
                      ((1 - s)[:, None] * e[:, 0] + s[:, None] * e[:, 1] - (1 - t)[:, None] * e[:, 2] - t[:, None] * e[:, 3]).norm(dim=1)])


def watch(problem):
    """Record, per truncated move: the most cut free body, its fraction, the size of its wanted and done motion, the
    smallest gap between bodies and to the ground, and how many pairs are in contact."""
    trace, plain, free = [], problem.truncate, ~problem.bodies.static
    n_vt = lambda: len(problem.snapshot.contacts.vertex_ids)  # noqa: E731

    def truncate(q, dq):
        res = plain(q, dq)
        a = torch.where(free, res.alpha, torch.ones_like(res.alpha))
        b = int(a.argmin())
        x, c = problem.bodies.positions(q), problem.snapshot.contacts
        wide = pair_distance(problem, x)
        k = int(wide.argmin()) if len(wide) else -1
        owner = problem.bodies.vertex_body
        if k < 0:
            pair = "-"
        elif k < n_vt():
            pair = f"vt {int(owner[c.vertex_ids[k].long()])}/{int(owner[problem.bridge.model.faces[c.face_ids[k].long(), 0].long()])}"
        else:
            e = problem.bridge.model.edges
            pair = f"ee {int(owner[e[c.edge_a[k - n_vt()].long(), 0].long()])}/{int(owner[e[c.edge_b[k - n_vt()].long(), 0].long()])}"
        wanted = float(problem.bodies.displacements(dq).norm(dim=1)[owner == b].max())
        trace.append(f"energy {problem.value(q):+.6e} body {b} cut {float(a[b]):.1e} of {1e3 * wanted:.2e} mm, {int((a < 0.1).sum())} bodies below 0.1 | gap {1e3 * float(wide[k]) if k >= 0 else -1:.1e} mm ({pair}), "
                     f"ground {1e3 * float(x[:, 1].min()):.1e} mm, {int((wide < problem.params.contact.radius).sum())} of {len(wide)} pairs touch")
        return res

    problem.truncate = truncate
    return trace


def finite_difference_hessian(problem, q, eps=1e-7):
    """The whole Hessian of the step's energy (free bodies), by central differences of the gradient."""
    n = q.numel()
    h = torch.zeros((n, n), dtype=q.dtype, device=q.device)
    for i in range(n):
        d = torch.zeros(n, dtype=q.dtype, device=q.device)
        d[i] = eps
        h[i] = ((problem.gradient(q + d.view_as(q)) - problem.gradient(q - d.view_as(q))) / (2 * eps)).reshape(-1)
    return (h + h.T) / 2


def use_variant(names):
    """Change one or more (comma-separated) things about Newton, to see what stalls:
    `energy` accepts a step only when the energy falls; `guarded` lets the residual decide only where the energy is flat to
    1e-9 of its size; `majorize` gives sliding friction its secant stiffness in every tangential direction; `exact`
    uses the true Hessian (finite differences) with its negative directions turned positive."""
    from rodeo.contact import nedo_bridge
    from rodeo.solvers import common, newton
    for name in filter(None, names.split(",")):
        if name in ("energy", "guarded"):
            slack = 0.0 if name == "energy" else 1e-9

            def backtrack(problem, q, g, res, step, armijo, max_backtracks):
                slope, e0, r0, s = float((g * step).sum()), problem.value(q), problem.residual(g), 1.0
                for _ in range(max_backtracks):
                    qt = q + s * step
                    e = problem.value(qt)
                    if e <= e0 + armijo * s * min(slope, 0.0) or (slack and e <= e0 + slack * max(abs(e0), 1.0)
                                                                 and problem.residual(problem.gradient(qt)) <= (1 - 0.1 * s) * r0):
                        if res.needs_refresh:
                            problem.refresh(qt)
                        return qt, problem.gradient(qt), res.alpha, s, True
                    s *= 0.5
                return None
            common._backtrack = backtrack
        elif name == "majorize":
            plain = nedo_bridge._friction

            def friction(lam, ut, eps):
                value, force, over, _, t = plain(lam, ut, eps)
                return value, force, over, over, t
            nedo_bridge._friction = friction
        elif name == "exact":
            def direction(problem, q, g, **_):
                problem.hessian_blocks(q)                       # for the coupled groups
                w, v = torch.linalg.eigh(finite_difference_hessian(problem, q) + torch.diag((1 - problem.free).expand_as(q).reshape(-1)))
                return (-(v @ ((v.T @ g.reshape(-1)) / w.abs().clamp_min(1e-9 * float(w.abs().max()))))).view_as(g)
            newton.newton_direction = direction
        else:
            raise ValueError(name)


def gaps(args):
    """Smallest gap between bodies and how many contacts are squeezed, per stored frame of a run."""
    folder = Path(args.run) / args.kind
    problem, q0, _, _, _ = make(load_scene(folder / "scene.npz"), settings(args.kind, args.setup, args.set))
    d = np.load(folder / f"{args.setup}.npz")
    for f in range(0, len(d["p"]), args.every):
        q = torch.as_tensor(np.concatenate([d["p"][f][:, None], np.swapaxes(d["A"][f], -1, -2)], 1), device=q0.device)
        problem.refresh(q)
        x = problem.bodies.positions(q)
        gap = 1e3 * pair_distance(problem, x)
        load = problem.bridge.pair_state(x, problem.snapshot).load
        print(f"frame {f:3d}: smallest gap {float(gap.min()) if len(gap) else -1:.4f} mm, to the ground {1e3 * float(x[:, 1].min()):.4f} mm, pairs below 0.1 mm: "
              f"{int((gap < 0.1).sum())}, largest pair force {float(load.max()) if len(load) else 0:.0f} N (ceiling {problem.params.contact.stiffness * problem.params.contact.radius:.0f} N)")


def capture(args):
    folder = Path(args.run) / args.kind
    scene = load_scene(folder / "scene.npz")
    problem, q, v, substeps, solve = make(scene, settings(args.kind, args.setup, args.set))
    if args.frame:
        d = np.load(folder / f"{args.setup}.npz")
        frame = lambda f: torch.as_tensor(np.concatenate([d["p"][f][:, None], np.swapaxes(d["A"][f], -1, -2)], 1), device=q.device)  # noqa: E731
        q, v = frame(args.frame), (frame(args.frame) - frame(args.frame - 1)) * float(d["fps"])
    steps, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < args.seconds:
        q_new, log, seconds = run_step(problem, solve, q, v)
        steps.append({"q": q.cpu(), "v": v.cpu(), "iterations": len(log.residual) - 1, "status": log.status, "seconds": seconds})
        print(f"{len(steps) - 1:3d}: {describe(problem, log, seconds)}", flush=True)
        v, q = problem.end_step(q_new), q_new
    out = Path(args.out) / f"{args.kind}_{args.setup.replace(' ', '_')}_{args.frame}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"scene": str(folder / "scene.npz"), "kind": args.kind, "setup": args.setup, "set": args.set, "steps": steps}, out)
    print(out)


def replay(args):
    data = torch.load(args.steps, weights_only=False)
    use_variant(args.variant)
    problem, q0, _, _, solve = make(load_scene(data["scene"]), settings(data["kind"], data["setup"], data["set"] + args.set))
    order = sorted(range(len(data["steps"])), key=lambda i: -data["steps"][i]["iterations"])[:args.worst]
    for i in order:
        s = data["steps"][i]
        trace = watch(problem) if args.trace else []
        _, log, seconds = run_step(problem, solve, s["q"].to(q0), s["v"].to(q0))
        print(f"{args.variant or 'as it is'} {' '.join(args.set)} step {i} (was {s['iterations']}): {describe(problem, log, seconds)}", flush=True)
        if args.trace:
            for k in range(len(log.residual)):
                if k < 30 or k % 20 == 0 or k > len(log.residual) - 6:
                    print(f"   {k:3d}  residual {log.relative[k]:.2e}  step {log.line_search[k]:.1e}  {trace[k - 1] if 0 < k <= len(trace) else ''}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    c = sub.add_parser("capture")
    c.add_argument("run")
    c.add_argument("kind")
    c.add_argument("--setup", default="rodeo")
    c.add_argument("--frame", type=int, default=0)
    c.add_argument("--seconds", type=float, default=60)
    c.add_argument("--out", default=str(REPO / "results/stall_steps"))
    r = sub.add_parser("replay")
    r.add_argument("steps")
    r.add_argument("--worst", type=int, default=3)
    r.add_argument("--trace", action="store_true")
    r.add_argument("--variant", default="", help="energy or exact, see use_variant")
    g = sub.add_parser("gaps")
    g.add_argument("run")
    g.add_argument("kind")
    g.add_argument("--setup", default="rodeo")
    g.add_argument("--every", type=int, default=4)
    for p in (c, r, g):
        p.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    {"capture": capture, "replay": replay, "gaps": gaps}[args.what](args)


if __name__ == "__main__":
    main()
