"""Build the RODEO Solver digital asset (a SOP).

    hython tools/houdini/build_hda.py [--out tools/houdini/otls/rodeo_solver.hda]

Inputs: packed pieces, constraint network. Inside: both inputs held at the start frame, and `rodeo_apply.py`, which
plays the rollout on the pieces. The Solve button runs `rodeo_node.py` from the folder above the asset's own, so
the asset must stay in this checkout (or set the environment variable RODEO_REPO to the checkout).
"""
import argparse
from pathlib import Path

import hou

HERE = Path(__file__).resolve().parent
TYPE = "rodeo::solver::1.0"
MODULE = '''
import os, sys
def _module():
    repo = os.environ.get("RODEO_REPO")
    library = kwargs["type"].definition().libraryFilePath()
    folder = os.path.join(repo, "tools", "houdini") if repo else os.path.dirname(os.path.dirname(library))
    if not os.path.isfile(os.path.join(folder, "rodeo_node.py")):
        raise hou.NodeError("rodeo_node.py is not in %s: keep the asset in its checkout or set RODEO_REPO" % folder)
    if folder not in sys.path:
        sys.path.append(folder)
    import rodeo_node
    return rodeo_node
def solve(node):
    return _module().solve(node)
def on_solve(node):
    _module().on_solve(node)
'''


def number(name, label, default, help, low=0.0, high=1.0, **kw):
    return hou.FloatParmTemplate(name, label, 1, (default,), min=low, max=high, help=help, **kw)


def integer(name, label, default, help, low=1, high=100, strict=True, **kw):
    return hou.IntParmTemplate(name, label, 1, (default,), min=low, max=high, min_is_strict=strict, help=help, **kw)


def toggle(name, label, default, help, **kw):
    return hou.ToggleParmTemplate(name, label, default, help=help, **kw)


def text(name, label, default, help, **kw):
    return hou.StringParmTemplate(name, label, 1, (default,), help=help, **kw)


def only_when(template, rule):
    template.setConditional(hou.parmCondType.HideWhen, rule)
    return template


def disabled_when(template, rule):
    template.setConditional(hou.parmCondType.DisableWhen, rule)
    return template


def parameters():
    solve = hou.ButtonParmTemplate("solve", "Solve", help="Solve from the start frame. Esc stops it and keeps the frames done.",
                                   script_callback="hou.phm().on_solve(kwargs['node'])",
                                   script_callback_language=hou.scriptLanguage.Python)
    status = text("status", "Status", "not solved yet", "What the last solve did.")
    status.setConditional(hou.parmCondType.DisableWhen, "{ frames != -1 }")       # read only
    rollout = text("rollout", "Rollout File", "$HIP/rodeo/$HIPNAME.$OS.npz", "The solved motion. The scene file and the "
                   "run's metrics are written beside it.", string_type=hou.stringParmType.FileReference)
    reload = integer("reload", "Reload", 0, "", low=0, is_hidden=True)
    folder = lambda name, label, items: hou.FolderParmTemplate(name, label, items, hou.folderType.Tabs)  # noqa: E731
    return [
        solve, status,
        integer("startframe", "Start Frame", 1, "The inputs are read at this frame and held: the pieces' rest pose.",
                low=1, high=240, strict=False),
        integer("frames", "Frames", 48, "Frames to simulate after the start frame.", high=240),
        rollout, reload,
        folder("solver_tab", "Solver", [
            hou.MenuParmTemplate("solver", "Solver", ("newton", "cg", "hybrid"),
                                 ("Newton", "Newton, Conjugate Gradients (Large Scenes)", "Network + Newton"), 0,
                                 help="Newton: the reference, with a dense matrix; slow from a few hundred pieces on. "
                                      "Conjugate Gradients: the same steps without the dense matrix, for large scenes "
                                      "(1000 pieces at 2.7 s a step, where Newton took 7.8 s at 500). Network + Newton: the "
                                      "trained network first; not faster than either once every step is solved."),
            integer("substeps", "Substeps", 5, "Solver steps per frame. 5 at 24 fps is the tested 1/120 s.", high=20),
            only_when(integer("maxiters_newton", "Max Iterations", 300, "Fewer is faster and less converged; a step "
                              "stops early at the tolerance.", high=300), "{ solver != newton }"),
            only_when(integer("maxiters_cg", "Max Iterations", 300, "Fewer is faster and less converged; a step "
                              "stops early at the tolerance.", high=300), "{ solver != cg }"),
            only_when(integer("maxiters_hybrid", "Max Newton Iterations", 10, "Newton iterations after the network's 20.",
                              high=100), "{ solver != hybrid }"),
            number("tolerance", "Tolerance", 1e-6, "A step is done when its remaining force is this fraction of the "
                   "scene's weight.", high=1e-2, min_is_strict=True),
            toggle("deterministic", "Repeatable", False, "The same scene gives exactly the same result on the same GPU. Slower."),
        ]),
        folder("physics_tab", "Physics", [
            number("gravity", "Gravity", 9.81, "m/s², downwards.", high=20.0),
            number("friction", "Friction", 0.6, "Between pieces, and with the ground.", min_is_strict=True),
            number("density", "Density", 1000.0, "kg/m³, for pieces without a `density` point attribute.", high=10000.0,
                   min_is_strict=True),
            toggle("useground", "Ground Plane", True, ""),
            disabled_when(number("groundheight", "Ground Height", 0.0, "", low=-10.0, high=10.0), "{ useground == 0 }"),
            number("inset", "Shrink Pieces", 0.0025, "Metres. Fractured pieces touch and contact needs a gap, so each one "
                   "is shrunk by this for the solve only. Keep it under half the thinnest piece.", high=0.02,
                   min_is_strict=True),
            number("contactceiling", "Contact Strength", 2.0, "How many times the weight of all moving pieces one contact point can "
                   "carry before it is pressed flat; then nothing near it can move, and an impact stops dead. A hard hit needs about "
                   "speed / (9.81 × step time): 100 for 8 m/s at 120 steps a second. More costs iterations.", low=1.0, high=200.0,
                   min_is_strict=True),
            toggle("usemaxedge", "Subdivide Surfaces", True, "Contact is found at the vertices, so large faces need more of them."),
            disabled_when(number("maxedge", "Max Edge Length", 0.04, "Metres.", low=0.005, high=0.5, min_is_strict=True),
                          "{ usemaxedge == 0 }"),
        ]),
        folder("glue_tab", "Glue", [
            number("gluestrength", "Strength", 2.0e4, "Pascal: force per glued area at which a bond breaks, times the "
                   "constraint's `strength` attribute (negative: never breaks).", high=1e6, min_is_strict=True),
            number("gluestiffness", "Stiffness", 2.0e8, "N/m³: how little a bond gives before it breaks.", high=1e9,
                   min_is_strict=True),
            toggle("houdiniglue", "Break as Houdini Glue", False, "On: a bond breaks as Houdini's glue does, by the impulse "
                   "of hits building up, at the constraint's own `strength`, `impulse_halflife` and `propagate_rate` (as RBD "
                   "Constraint Properties writes them); Strength above is not used. Off: Strength times the `strength` attribute."),
            toggle("gluedcollide", "Glued Pieces Collide", False, "Off: two glued pieces are not checked against each other while "
                   "their glue holds, if it breaks before it can close the gap between them (unbreakable glue always collides). "
                   "Same result; a fast glued object needs far fewer iterations."),
        ]),
        folder("machine_tab", "Computer", [
            hou.MenuParmTemplate("machine", "Solve On", ("local", "ssh"), ("This Computer (WSL)", "Another Computer (SSH)"), 0),
            only_when(text("distro", "WSL Distribution", "Ubuntu", ""), "{ machine != local }"),
            only_when(text("host", "Host", "", "user@computer, with key login: nothing can ask for a password here."),
                      "{ machine != ssh }"),
            only_when(integer("port", "Port", 22, "", high=65535), "{ machine != ssh }"),
            only_when(text("repo", "Checkout There", "/mnt/c/rodeo", "RODEO on that computer, as the SSH shell sees it. "
                           "It must be at the same version as this one."), "{ machine != ssh }"),
        ]),
    ]


def build(out):
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    geo = hou.node("/obj").createNode("geo", "rodeo_build")
    subnet = geo.createNode("subnet", "rodeo_solver")
    inputs = subnet.indirectInputs()
    for k, name in enumerate(("rest_pieces", "rest_constraints")):
        hold = subnet.createNode("timeshift", name)
        hold.setInput(0, inputs[k])
        hold.parm("frame").deleteAllKeyframes()
        hold.parm("frame").setExpression('ch("../startframe")', hou.exprLanguage.Hscript)
    play = subnet.createNode("python", "playback")
    group = play.parmTemplateGroup()
    group.append(hou.StringParmTemplate("npz", "Rollout (.npz)", 1))
    group.append(hou.IntParmTemplate("frame_offset", "Frame Offset", 1))
    group.append(hou.IntParmTemplate("reload", "Reload", 1))
    play.setParmTemplateGroup(group)
    play.setInput(0, subnet.node("rest_pieces"))
    play.parm("npz").set('`chs("../rollout")`')
    play.parm("frame_offset").setExpression('ch("../startframe")', hou.exprLanguage.Hscript)
    play.parm("reload").setExpression('ch("../reload")', hou.exprLanguage.Hscript)
    play.parm("python").set((HERE / "rodeo_apply.py").read_text(encoding="utf-8") .replace(
        "node = hou.pwd()\n", 'node = hou.pwd()\nnode.evalParm("reload")      # changes with every solve\n', 1))
    end = subnet.createNode("output", "OUT")
    end.setInput(0, play)
    end.setDisplayFlag(True)
    end.setRenderFlag(True)
    subnet.layoutChildren()

    node = subnet.createDigitalAsset(name=TYPE, hda_file_name=str(out).replace("\\", "/"), description="RODEO Solver",
                                     min_num_inputs=1, max_num_inputs=2)
    definition = node.type().definition()
    templates = hou.ParmTemplateGroup()
    for template in parameters():
        templates.append(template)
    definition.setParmTemplateGroup(templates)
    definition.addSection("PythonModule", MODULE.strip() + "\n")
    definition.setExtraFileOption("PythonModule/IsPython", True)
    definition.addSection("MessageNodes", "playback")          # its warnings show on the asset
    definition.setIcon("SOP_rbdbulletsolver")
    definition.save(str(out).replace("\\", "/"), node)
    geo.destroy()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "otls/rodeo_solver.hda"))
    print("built", build(ap.parse_args().out))
