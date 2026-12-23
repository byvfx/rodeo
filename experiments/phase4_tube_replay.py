"""Phase 4: the first steps of the concrete tube, one line per step: how Newton ended, the tube's speed, the bonds broken.
For a step that did not converge, one line per iteration: residual, line search scale, truncation fractions of the moving pieces.

    tools/wsl/py.sh experiments/phase4_tube_replay.py <steps> <label:key=value,key=value> ...

Each label is a run of configs/phase4_tube.yaml with those settings (as `--set` takes them), e.g.
    experiments/phase4_tube_replay.py 50 "n3e6:glue.strength_per_area=3e6,glue.stiffness_per_area=3e10"
Logs of 2026-12-21: results/2026-12-21_phase4_tube_post/debug/."""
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

SCENE = REPO / "results/2026-12-20_phase4_tube/scene_v003.npz"

for spec in sys.argv[2:]:
    label, _, sets = spec.partition(":")
    cfg = yaml.safe_load((REPO / "configs/phase4_tube.yaml").read_text())
    override(cfg, [s for s in sets.split(",") if s])
    bodies, q0, v0, cs, *_ = build(load_scene(SCENE), cfg)
    dt = 1 / float(cfg["fps"])
    cfg["contact"]["stiffness"] = contact_stiffness(bodies, cfg)
    p = AbdParams(dt=dt, gravity=float(cfg["gravity"]), kappa=float(cfg["kappa"]), lagged_friction=True, glued_gap=glued_gap(cfg),
                  contact=ContactParams(**{k: float(v) for k, v in cfg["contact"].items()}, ground_y=0.0))
    pr = AbdProblem(bodies, q0, p, cs)
    solve, kw, _ = make_solver(dict(cfg["solvers"][cfg.get("solver", "newton")]), pr, cfg)
    w = torch.where(bodies.static, 0, bodies.mass)
    w = w / w.sum()
    last = [q0]
    print("==", label, sets, flush=True)
    rows = []
    real = pr.truncate

    def spy(q, d, real=real, rows=rows):
        r = real(q, d)
        f = ~bodies.static
        a = r.alpha[f]
        rows.append("a free min %.1e med %.1e, |d| max %.1e mm" % (float(a.min()), float(a.median()),
                                                                   1e3 * float(d[f][:, 0].norm(dim=1).max())))
        return r

    pr.truncate = spy

    def on_step(step, q, log, pr=pr, rows=rows, last=last, w=w, dt=dt):
        v = ((q[:, 0] - last[0][:, 0]) * w[:, None]).sum(0) / dt
        last[0] = q.clone()
        print("step %3d speed %5.2f it %3d %-10s res %.1e -> %.1e broken %d"
              % (step, v.norm(), len(log.residual) - 1, log.status, log.residual[0] / pr.force_scale,
                 log.residual[-1] / pr.force_scale, pr.counters.get("broken", 0)), flush=True)
        if log.status != "converged":
            for k, r in enumerate(rows[:60]):
                print("     it %d res %.2e s %.1e | %s" % (k, log.residual[min(k, len(log.residual) - 1)] / pr.force_scale,
                                                         (log.line_search + [0] * 99)[k + 1], r))
        rows.clear()

    simulate(pr, q0, int(sys.argv[1]), solve, v0=v0, keep_logs_every=0, on_step=on_step, **kw)
