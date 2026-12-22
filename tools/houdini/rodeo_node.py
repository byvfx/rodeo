"""Behind the RODEO Solver node (built by build_hda.py): its Solve button. Runs in Houdini's Python."""
from pathlib import Path

import hou

import rodeo_scene


def settings(node):
    """The node's parameters as overrides of configs/phase4_houdini.yaml."""
    value = node.evalParm
    solver = node.parm("solver").evalAsString()
    return {
        "fps": value("substeps") * hou.fps(),
        "gravity": value("gravity"),
        "contact.friction": value("friction"),
        "contact_ceiling": value("contactceiling"),
        "glued_contact": bool(value("gluedcollide")),
        "houdini_glue": bool(value("houdiniglue")),
        "ground": value("groundheight") if value("useground") else None,
        "inset": value("inset"),
        "max_edge": value("maxedge") if value("usemaxedge") else None,
        "glue.stiffness_per_area": value("gluestiffness"),
        "glue.strength_per_area": value("gluestrength"),
        "solvers.%s.max_iters" % solver: value("maxiters_" + solver),
        "solvers.%s.rel_tol" % solver: value("tolerance"),
    }


def describe(metrics, frames, seconds):
    text = "%s: %d of %d frames in %.0f s, %.0f ms/step on %s; %d of %d constraints broken; penetration %.3f mm" % (
        metrics["status"], metrics["steps_done"] // metrics["substeps"], frames, seconds,
        metrics["ms_per_step_mean"] or 0, metrics["gpu"], metrics["broken"], metrics["constraints"],
        metrics["penetration_mm_max"])
    if metrics.get("switched"):
        text += "; %d glue bonds turned soft" % metrics["switched"]
    if metrics.get("steps_not_converged"):
        text += "; %d of %d steps not fully solved (more Max Iterations or Substeps may help)" % (
            metrics["steps_not_converged"], metrics["steps_done"])
    ignored = metrics.get("constraints_ignored")
    if ignored:
        text += "; NOT SOLVED (glue and Soft are read): " + ", ".join("%d %s" % (n, kind) for kind, n in sorted(ignored.items()))
    return text


def solve(node):
    """Export the inputs at the start frame, run the solver, show the result. Returns the metrics, None if cancelled."""
    import time

    pieces, constraints = node.node("rest_pieces"), node.node("rest_constraints")
    if node.input(0) is None:
        raise hou.NodeError("connect the packed pieces to the first input")
    remote = node.parm("machine").evalAsString() == "ssh"
    if remote and not node.evalParm("host").strip():
        raise hou.NodeError("set the Host to solve on (user@computer)")
    rollout = Path(node.evalParm("rollout"))
    frames = node.evalParm("frames")
    start = time.monotonic()
    state = {"percent": 0.0, "text": "Exporting", "cancelled": False}
    with hou.InterruptableOperation("Solving %s" % node.name(), long_operation_name="RODEO", open_interrupt_dialog=True) as op:
        def cancelled():
            if not state["cancelled"]:
                try:
                    op.updateLongProgress(state["percent"], state["text"])
                except hou.OperationInterrupted:
                    state["cancelled"] = True
            return state["cancelled"]

        def echo(line):
            if line.startswith("frame "):
                done, total = line.split()[1].split("/")
                state.update(percent=int(done) / int(total), text="Frame %s of %s" % (done, total))

        scene = rollout.with_name(rollout.stem + ".scene.npz")
        info = rodeo_scene.export(pieces.geometry(), constraints.geometry() if node.input(1) is not None else None,
                                  scene, hou.fps(), density=node.evalParm("density"))
        state["text"] = "Starting the solver on %s (%d pieces)" % (
            node.evalParm("host") if remote else "this computer", info["pieces"])
        where = {"host": node.evalParm("host").strip(), "port": node.evalParm("port"), "repo": node.evalParm("repo")} \
            if remote else {"distro": node.evalParm("distro")}
        try:
            metrics = rodeo_scene.solve(scene, rollout, frames=frames, solver=node.parm("solver").evalAsString(),
                                        settings=settings(node), deterministic=bool(node.evalParm("deterministic")),
                                        echo=echo, cancelled=cancelled, **where)
        except rodeo_scene.Cancelled as e:
            node.parm("status").set(str(e))
            return None
    node.parm("status").set(describe(metrics, frames, time.monotonic() - start))
    node.parm("reload").set(node.evalParm("reload") + 1)                 # the playback node reads the file again
    return metrics


def on_solve(node):
    """The button: errors go to a message box, and to the node's Status."""
    try:
        metrics = solve(node)
    except (hou.Error, RuntimeError, OSError) as e:
        text = e.instanceMessage() if isinstance(e, hou.Error) else str(e)
        node.parm("status").set("failed: " + text.strip().splitlines()[-1])
        if not hou.isUIAvailable():
            raise
        hou.ui.displayMessage("RODEO could not solve.", severity=hou.severityType.Error, details=text,
                              details_expanded=True)
        return
    if metrics is not None and hou.isUIAvailable() and metrics["status"] != "complete":
        hou.ui.setStatusMessage("RODEO: " + node.evalParm("status"), hou.severityType.Warning)
