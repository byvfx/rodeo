"""Phase 4: cost of a time step before and after the contact kernels and the line search change
(configs/phase4_contact_kernels.yaml).

    python experiments/phase4_contact_kernels.py [--config ...] [--out results/<date>_phase4_contact_kernels] [--summarize]

First the start states are made once, with this checkout (`starts/<scene>.npz`). Then every run is its own process that
imports `rodeo` from one variant's checkout and takes one step from each start (`runs/<variant>_r<i>.json` and `.npz`
with the end states); a run that exists is not repeated. Variants alternate run by run. Last, one step is repeated from one
state (`repeats` in the config, `runs/repeats_<variant>.json`) to see how often it ends in another state.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]


def build(cfg, spec, checkout):
    """(problem, q0, solve, solver settings) of a scene, with the `rodeo` package of `checkout`."""
    sys.path.insert(0, str(checkout))
    import torch
    import rodeo
    from rodeo.abd.bodies import AffineBodies
    from rodeo.contact.nedo_bridge import ContactParams
    from rodeo.scenes.pile import hull_pile
    from rodeo.solvers import block_descent, newton
    from rodeo.solvers.problem import AbdParams, AbdProblem

    if Path(rodeo.__file__).resolve().parents[1] != Path(checkout).resolve():
        raise RuntimeError(f"rodeo comes from {rodeo.__file__}, not from {checkout}")
    if spec["kind"] == "hull_pile":
        meshes, _ = hull_pile(count=spec["count"], layers=spec["layers"], seed=0)
    else:
        with np.load(REPO / spec["file"]) as z:
            points, faces, owner = z["rest_points"], z["faces"], z["vertex_body"]
        meshes = []
        for b in range(int(owner.max()) + 1):
            ids = np.flatnonzero(owner == b)
            meshes.append((points[ids], np.searchsorted(ids, faces[owner[faces[:, 0]] == b])))
    bodies, q0 = AffineBodies.from_meshes(meshes, float(spec.get("density", 1000.0)), device="cuda", dtype=torch.float64)
    contact = {**cfg["contact"], **{k: spec[k] for k in ("stiffness", "friction") if k in spec}}
    params = AbdParams(dt=cfg["dt"], gravity=cfg["gravity"], kappa=float(cfg["kappa"]),
                       contact=ContactParams(**{k: float(v) for k, v in contact.items()}))
    solve = {"newton": newton, "cg": block_descent}[spec["solver"]].solve_step
    return AbdProblem(bodies, q0, params), q0, solve, dict(cfg["solvers"][spec["solver"]])


def step(problem, q, v, solve, kw):
    problem.begin_step(q, v)
    q, log = solve(problem, q, **kw)
    return q, problem.end_step(q), log


def make_starts(cfg, name, spec, path):
    import torch
    problem, q, solve, kw = build(cfg, spec, REPO)
    if spec["kind"] == "rollout":
        with np.load(REPO / spec["file"]) as z:
            com, p, A, fps = z["com_rest"], z["p"].astype(float), z["A"].astype(float), float(z["fps"])
        ours = q[:, 0].cpu().numpy()            # our rest frame's origin against the file's

        def state(k):
            out = np.zeros((len(com), 4, 3))
            out[:, 0] = p[k] + np.einsum("bij,bj->bi", A[k], ours - com)
            out[:, 1:] = np.swapaxes(A[k], 1, 2)
            return out
        starts = [(state(f), (state(f) - state(f - 1)) * fps) for f in spec["frames"]]
    else:
        starts, v = [], torch.zeros_like(q)
        for i in range(max(spec["start_steps"]) + 1):
            if i in spec["start_steps"]:
                starts.append((q.cpu().numpy(), v.cpu().numpy()))
            q, v, _ = step(problem, q, v, solve, kw)
    np.savez(path, q=np.stack([s[0] for s in starts]), v=np.stack([s[1] for s in starts]))
    print(f"{name}: {len(starts)} start states", flush=True)


def worker(cfg, checkout, starts, out):
    """One step from every start of every scene; times exclude a short warm-up step per scene."""
    rows, ends = {}, {}
    for name, spec in cfg["scenes"].items():
        problem, _, solve, kw = build(cfg, spec, checkout)
        import torch
        with np.load(starts / f"{name}.npz") as z:
            qs, vs = (torch.as_tensor(z[k], device="cuda") for k in ("q", "v"))
        step(problem, qs[0], vs[0], solve, {**kw, "max_iters": 3})
        rows[name] = []
        for i, (q, v) in enumerate(zip(qs, vs)):
            problem.counters = dict.fromkeys(problem.counters, 0)
            torch.cuda.synchronize()
            t = time.perf_counter()
            q1, _, log = step(problem, q, v, solve, kw)
            torch.cuda.synchronize()
            rows[name].append({"seconds": time.perf_counter() - t, "iterations": len(log.residual) - 1, "status": log.status,
                               "values": problem.counters["value"], "residual": log.residual[-1] / max(log.residual[0], 1e-300)})
            ends[f"{name}_{i}"] = problem.bodies.positions(q1).cpu().numpy()
        rows[name + "/size"] = {"bodies": problem.bodies.num_bodies, "triangles": len(problem.bodies.faces)}
        del problem
        torch.cuda.empty_cache()
    np.savez(out.with_suffix(".npz"), **ends)
    out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "scenes": rows}, indent=1))


def repeat(cfg, checkout, root, out):
    """The `repeats` step, over and over: distance of its end state from `before`'s first run, iterations, energy."""
    spec = cfg["repeats"]
    name, start = spec["scene"], spec["start"]
    problem, _, solve, kw = build(cfg, cfg["scenes"][name], checkout)
    import torch
    with np.load(root / "starts" / f"{name}.npz") as z:
        q, v = (torch.as_tensor(z[k][start], device="cuda") for k in ("q", "v"))
    with np.load(root / "runs" / f"{next(iter(cfg['variants']))}_r0.npz") as z:
        ref = torch.as_tensor(z[f"{name}_{start}"], device="cuda")
    rows = []
    for _ in range(spec["count"]):
        problem.begin_step(q, v)
        q1, log = solve(problem, q, **kw)
        rows.append({"end_mm": 1e3 * float((problem.bodies.positions(q1) - ref).norm(dim=1).max()), "status": log.status,
                     "iterations": len(log.residual) - 1, "energy": problem.value(q1)})
    out.write_text(json.dumps(rows, indent=1))


def summarize_repeats(cfg, root):
    spec = cfg["repeats"]
    data = {v: json.loads((root / "runs" / f"repeats_{v}.json").read_text()) for v in spec["variants"]}
    usual = np.median([r["energy"] for rows in data.values() for r in rows if r["end_mm"] < 0.1])
    text = [f"## One step repeated: {spec['scene']}, start {spec['start']}, {spec['count']} times\n",
            "Usual end state: within 0.1 mm of the first run of `before`. Energy in the solver's units, against the usual state's.\n",
            "| variant | usual end state | another one: distance mm (energy difference) | not converged |", "|---|---|---|---|"]
    for v, rows in data.items():
        other = [f"{r['end_mm']:.2f} ({r['energy'] - usual:+.1e})" for r in rows if r["end_mm"] >= 0.1]
        text.append(f"| {v} | {len(rows) - len(other)} | {len(other)}{': ' if other else ''}{', '.join(other)} | "
                    f"{sum(r['status'] != 'converged' for r in rows)} |")
    return text + [""], data


def summarize(cfg, root):
    runs = {v: [root / "runs" / f"{v}_r{i}.json" for i in range(cfg["runs"])] for v in cfg["variants"]}
    data = {v: [json.loads(p.read_text()) for p in ps if p.exists()] for v, ps in runs.items()}
    base = next(iter(cfg["variants"]))
    gpu = next(d["gpu"] for ds in data.values() for d in ds)
    text = [f"# Time step before and after the contact kernels and the line search change\n\nGPU: {gpu}. {cfg['runs']} runs per "
            "variant, alternating, one step from each start state. Mean over the starts, then mean (smallest to largest) over "
            "the runs. End states: the largest distance of any vertex from the first run of `before`, any start.\n",
            "Commits: " + ", ".join(f"`{k}` {v['commit']}" for k, v in cfg["variants"].items()) + ".\n"]
    record = {"gpu": gpu, "config": cfg, "runs": data, "table": {}}
    for name in cfg["scenes"]:
        size = data[base][0]["scenes"][name + "/size"]
        text += [f"## {name} ({size['bodies']} bodies, {size['triangles']} triangles)\n",
                 "| variant | ms/step | speedup | iterations | ms/iteration | speedup | energy evaluations/iteration | not converged | end states, mm |",
                 "|---|---|---|---|---|---|---|---|---|"]
        ref = {k: v for k, v in np.load(runs[base][0].with_suffix(".npz")).items() if k.startswith(name + "_")}
        first = None
        for v, ds in data.items():
            rows = [d["scenes"][name] for d in ds]
            ms = np.array([1e3 * np.mean([r["seconds"] for r in rs]) for rs in rows])
            it = np.array([np.mean([r["iterations"] for r in rs]) for rs in rows])
            per = np.array([1e3 * sum(r["seconds"] for r in rs) / sum(r["iterations"] for r in rs) for rs in rows])
            values = np.mean([sum(r["values"] for r in rs) / sum(r["iterations"] for r in rs) for rs in rows])
            bad = sum(r["status"] != "converged" for rs in rows for r in rs)
            far = 0.0
            for p in runs[v]:
                if p.exists():
                    with np.load(p.with_suffix(".npz")) as z:
                        far = max(far, *(1e3 * float(np.linalg.norm(z[k] - ref[k], axis=1).max()) for k in ref))
            first = first or (ms.mean(), per.mean())
            text.append(f"| {v} | {ms.mean():.0f} ({ms.min():.0f} to {ms.max():.0f}) | {first[0] / ms.mean():.2f} | {it.mean():.1f} "
                        f"({it.min():.1f} to {it.max():.1f}) | {per.mean():.1f} | {first[1] / per.mean():.2f} | {values:.1f} | "
                        f"{bad} of {sum(map(len, rows))} | {far:.2g} |")
            record["table"].setdefault(name, {})[v] = {
                "ms_per_step": ms.mean(), "iterations": it.mean(), "ms_per_iteration": per.mean(), "speedup_step": first[0] / ms.mean(),
                "speedup_iteration": first[1] / per.mean(), "values_per_iteration": values, "not_converged": bad, "end_mm_max": far}
        text.append("")
    if cfg.get("repeats"):
        more, record["repeats"] = summarize_repeats(cfg, root)
        text += more
    (root / "summary.md").write_text("\n".join(text), encoding="utf-8")
    (root / "metrics.json").write_text(json.dumps(record, indent=1, default=float))
    print("\n".join(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase4_contact_kernels.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--starts", action="store_true", help="only make the start states")
    ap.add_argument("--summarize", action="store_true", help="tables from the runs on disk, no new runs")
    ap.add_argument("--worker", nargs=2, metavar=("CHECKOUT", "FILE"), help="(internal) one run")
    ap.add_argument("--repeat-worker", nargs=2, metavar=("CHECKOUT", "FILE"), help="(internal) the repeated step")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.out).resolve() if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    if args.worker:
        return worker(cfg, Path(args.worker[0]), root / "starts", Path(args.worker[1]))
    if args.repeat_worker:
        return repeat(cfg, Path(args.repeat_worker[0]), root, Path(args.repeat_worker[1]))
    for folder in ("starts", "runs"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        for name, spec in cfg["scenes"].items():
            if not (root / "starts" / f"{name}.npz").exists():
                make_starts(cfg, name, spec, root / "starts" / f"{name}.npz")
        if args.starts:
            return
        for i in range(cfg["runs"]):
            for v, spec in cfg["variants"].items():
                out = root / "runs" / f"{v}_r{i}.json"
                if not out.exists():
                    print(f"--- {v} run {i}", flush=True)
                    subprocess.run([sys.executable, __file__, "--config", args.config, "--out", str(root), "--worker",
                                    str((REPO / spec["checkout"]).resolve()), str(out)], check=True, stdout=subprocess.DEVNULL)
        jobs = []
        for v in (cfg.get("repeats") or {}).get("variants", []):
            out = root / "runs" / f"repeats_{v}.json"
            if not out.exists():
                jobs.append(subprocess.Popen([sys.executable, __file__, "--config", args.config, "--out", str(root), "--repeat-worker",
                                              str((REPO / cfg["variants"][v]["checkout"]).resolve()), str(out)], stdout=subprocess.DEVNULL))
        if any([j.wait() for j in jobs]):
            raise RuntimeError("a repeat worker failed")
    summarize(cfg, root)


if __name__ == "__main__":
    main()
