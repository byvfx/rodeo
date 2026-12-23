"""The RODEO Solver node, used as a person would: the bridge's wall, Solve, play back, solve again, cancel.

    hython tools/houdini/verify_node.py <out_dir> [--frames 6] [--host user@computer --port 22 --repo /mnt/c/rodeo]

Builds the asset, then checks: an unsolved node shows the rest pose and says so; the shown pieces match the rollout,
from a start frame other than 1; solving again to the same file shows the new result; a cancelled solve keeps the
frames done and leaves no solver behind; constraints that are not glue are reported; a missing host is an error.
Writes <out_dir>/node.hip and metrics.json. Exit code 1 if a check fails.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import hou
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_hda  # noqa: E402
import rodeo_scene  # noqa: E402
import verify_bridge  # noqa: E402

START = 5


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def solvers_running(args):
    find = "pgrep -fc '[s]olve_scene.py' || true"
    cmd = ["ssh", "-o", "BatchMode=yes", "-p", str(args.port), args.host, find] if args.host else \
        ["wsl", "-d", "Ubuntu", "--", "bash", "-c", find]
    return int(subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True).stdout.split()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--host", default="")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--repo", default="/mnt/c/rodeo")
    args = ap.parse_args()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset = build_hda.build(HERE / "otls/rodeo_solver.hda")
    geo, pieces, glue = verify_bridge.build(40, 6.0, 24.0)
    hou.hda.installFile(str(asset).replace("\\", "/"))
    hou.hipFile.save(str(out / "node.hip").replace("\\", "/"))
    node = geo.createNode(build_hda.TYPE, "rodeo_solver")
    node.setInput(0, pieces)
    node.setInput(1, glue)
    node.setParms({"startframe": START, "frames": args.frames})
    checks, solves = {}, {}

    rollout = Path(node.evalParm("rollout"))
    for old in rollout.parent.glob(rollout.stem + "*"):
        old.unlink()
    node.cook(force=True)
    checks["unsolved: rest pose and a warning"] = (
        len(node.geometry().prims()) == len(pieces.geometry().prims())
        and any("not solved yet" in w for w in node.warnings()) and not node.errors())

    node.parm("machine").set("ssh")
    try:
        node.hdaModule().solve(node)
        checks["no host is an error"] = False
    except hou.NodeError as e:
        checks["no host is an error"] = "Host" in e.instanceMessage()
    if args.host:
        node.setParms({"host": args.host, "port": args.port, "repo": args.repo})
    else:
        node.parm("machine").set("local")

    def solved(label):
        node.parm("solve").pressButton()                     # raises without a UI
        print(label, "|", node.evalParm("status"), flush=True)
        solves[label] = json.loads(Path(str(rollout) + ".json").read_text())
        data, scene = load(rollout), load(rollout.with_name(rollout.stem + ".scene.npz"))
        rows, same_pieces = verify_bridge.check_playback(node, data, scene, start=START)
        checks[label] = (solves[label]["status"] == "complete" and len(data["p"]) == args.frames + 1 and same_pieces
                         and all(r["max_error_m"] < verify_bridge.POSITION_TOL for r in rows)
                         and rows[-1]["max_displacement_m"] > 0.01)
        return data

    first = solved("solve and play back")
    geo.node("ball_velocity").parm("snippet").set("v@v = set(0, 0, -3); f@density = 3000;")
    kinds = geo.node("glue").parm("snippet")
    kinds.set('s@constraint_name = @primnum < 10 ? "Hard" : "Glue";')
    node.setParms({"gluestrength": 4.0e4, "tolerance": 2e-6, "maxiters_newton": 150})
    second = solved("solve again to the same file")
    checks["the second solve differs"] = float(np.abs(first["p"] - second["p"]).max()) > 0.01
    used = solves["solve again to the same file"]["settings"]
    checks["parameters reach the solver"] = (used["glue"]["strength_per_area"] == 4.0e4 and used["fps"] == 120
                                             and used["solvers"]["newton"] == {"kind": "newton", "max_iters": 150, "rel_tol": 2e-6})
    checks["other constraints are reported"] = (
        solves["solve again to the same file"]["constraints_ignored"] == {"Hard": 10} and "10 Hard" in node.evalParm("status"))

    seen = []
    where = {"host": args.host, "port": args.port, "repo": args.repo} if args.host else {}
    stopped = rodeo_scene.solve(rollout.with_name(rollout.stem + ".scene.npz"), out / "cancelled.npz", frames=200,
                                echo=seen.append, cancelled=lambda: any(x.startswith("frame 2/") for x in seen), **where)
    kept = len(load(out / "cancelled.npz")["p"])
    print("cancelled |", stopped["status"], "|", kept, "frames kept", flush=True)
    checks["cancel keeps the frames done"] = stopped["status"].startswith("stopped by the user") and 3 <= kept <= 5
    checks["cancel leaves no solver running"] = solvers_running(args) == 0

    geo.layoutChildren()
    node.setDisplayFlag(True)
    node.setRenderFlag(True)
    hou.hipFile.save()
    ok = all(checks.values())
    keep = ("status", "pieces", "constraints", "constraints_ignored", "broken", "steps", "ms_per_step_mean", "iterations_mean",
            "penetration_mm_max", "gpu", "solver")
    (out / "metrics.json").write_text(json.dumps({
        "houdini": hou.applicationVersionString(), "ok": ok, "checks": checks,
        "solves": {k: {m: v.get(m) for m in keep} for k, v in solves.items()}}, indent=1))
    for name, passed in checks.items():
        print("ok    " if passed else "FAILED", name)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
