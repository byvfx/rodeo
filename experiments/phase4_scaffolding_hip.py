"""Houdini half of experiments/phase4_scaffolding.py (hython): one shot's hip, RODEO scene and Bullet run.

    hython experiments/phase4_scaffolding_hip.py <prep.npz> <shot.json> <out_dir>

prep.npz: the pieces and glue as experiments/phase4_scaffolding.py prepared them. Snapping standards (shot.json `snap`)
are each clipped at `height` into <name>_lo, which gets `velocity`, and <name>_hi; their bonds go to the half they sit on
(`free_lower`: the lower half loses its bonds).
Writes <out_dir>/scaffolding.hip (pieces and glue as files beside it, an RBD Bullet Solver with the shot's settings;
Bullet collides with RODEO's contact shapes, one convex hull per connected part),
scene_pieces.npz (the pieces as they are), scene.npz (RODEO's: each piece's contact shape from prep.npz `proxy_*`, with
`density_rodeo`; glue strength from the config)
and bullet.npz/.json from experiments/phase4_bending_hip.record_bullet.
"""
import json
import sys
import time
from pathlib import Path

import hou
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tools" / "houdini"), str(REPO / "experiments")]

import rodeo_scene  # noqa: E402
from phase4_bending_hip import piece_states, record_bullet, volume_centre  # noqa: E402


def verb(name, geo, **parms):
    v = hou.sopNodeTypeCategory().nodeVerb(name)
    v.setParms(parms)
    out = hou.Geometry()
    v.execute(out, [geo])
    return out


def piece_geometry(points, triangles, name):
    geo = hou.Geometry()
    geo.addAttrib(hou.attribType.Prim, "name", "")
    pts = geo.createPoints([hou.Vector3(*map(float, p)) for p in points])
    for t in triangles:
        poly = geo.createPolygon()
        for k in t[::-1]:                                  # Houdini winds clockwise seen from outside
            poly.addVertex(pts[int(k)])
    geo.setPrimStringAttribValues("name", (name,) * len(geo.prims()))
    return geo


def snapped(geo, name, height):
    """(lower, upper) halves of a piece cut by the plane y = height, each closed (the Clip node fills the cut; its
    verb cannot)."""
    work = hou.node("/obj").createNode("geo", "rodeo_snap")
    stash = work.createNode("stash")
    stash.parm("stash").set(geo)
    halves = []
    for op in ("above", "below"):
        clip = work.createNode("clip")
        clip.setInput(0, stash)
        clip.setParms({"clipop": op, "originy": height, "dirx": 0.0, "diry": 1.0, "dirz": 0.0, "dofill": 1})
        if clip.errors():
            raise RuntimeError("%s" % (clip.errors(),))
        halves.append(hou.Geometry(clip.geometry()))
    work.destroy()
    halves.sort(key=lambda g: g.boundingBox().center()[1])
    for half in halves:
        if not len(half.prims()):
            raise RuntimeError("the cut at y = %g misses %s" % (height, name))
    for half, suffix in zip(halves, ("_lo", "_hi")):
        half.setPrimStringAttribValues("name", (name + suffix,) * len(half.prims()))
    return halves


def packed(flat, names, density, v, active, friction, extra=None):
    geo = verb("pack", flat, packbyname=1, nameattribute="name", transfer_attributes="name")
    attribs = {"name": "", "density": 0.0, "active": 1, "v": (0.0, 0.0, 0.0), "w": (0.0, 0.0, 0.0), "friction": 0.5}
    handles = {k: geo.addAttrib(hou.attribType.Point, k, d) for k, d in attribs.items()}
    for k, value in (extra or {}).items():                 # the same for every piece (bullet_georep and such)
        geo.addAttrib(hou.attribType.Point, k, value)
    row = {n: i for i, n in enumerate(names)}
    for prim in geo.prims():
        n = prim.attribValue("name")
        i, point = row[n], prim.vertex(0).point()
        for k, value in (("name", n), ("density", float(density[i])), ("active", int(active[i])),
                         ("v", tuple(map(float, v[i]))), ("w", (0.0, 0.0, 0.0)), ("friction", float(friction))):
            point.setAttribValue(handles[k], value)
    return geo


def bend_settings(bend, code):
    """(Bullet glue strength, RODEO strength factor, Soft attributes or None) for joints of `code` (3: inside a part
    that fractures, bend["fracture"]: glue that breaks for good, no Soft; 1: inside a cut part, 2:
    inside a wrapped one, whose bend["wrap"] settings go over bend's)."""
    if code == 3:
        f = bend["fracture"]
        return float(f["bullet_glue_strength"]), float(f["strength"]), None
    over = bend.get("wrap", {}) if code == 2 else {}
    soft = dict(bend.get("soft", {}), **over.get("soft", {}), restlength=0.0)
    return (float(over.get("bullet_glue_strength", bend["bullet_glue_strength"])),
            float(over.get("strength", bend["strength"])), soft)


def weakness(weak, n):
    """The `weak_joints` entry (strength: RODEO factor, bullet: Bullet impulse) of the first name prefix `n` has, or None."""
    return next((w for prefix, w in weak.items() if n.startswith(prefix)), None)


def glue_geometry(names, a, b, points, bullet, inner=None, bend=None, weak=None):
    """Glue lines between pieces. With `bend`, the `inner` ones (codes 1 and 2: joints inside a cut part) are glue at
    `bend_settings`' Bullet strength that turns into a Soft constraint with its attributes where it breaks, as RBD
    Constraint Properties writes them (next_constraint_name Soft); with bend["wrap"]["soft_from_start"], the joints
    inside wrapped parts are that Soft constraint from the start. Joints between parts where a part's name starts with
    a `weak` prefix get its `bullet` strength (the smaller, where both do); code 3 joints have no successor."""
    geo = hou.Geometry()
    name = geo.addAttrib(hou.attribType.Point, "name", "")
    soft = {k: 0.0 for code in (1, 2) for k in (bend_settings(bend, code)[2] if bend else {})}
    weak = weak or {}
    strings = {"constraint_name": "Glue", "constraint_type": "all"}
    numbers = {"strength": bullet["glue_strength"], "impulse_halflife": bullet["glue_halflife"],
               "propagate_rate": bullet["glue_propagation"]}
    handles = {k: geo.addAttrib(hou.attribType.Prim, k, "") for k in list(strings) + ["next_constraint_name",
                                                                                       "next_constraint_type"]}
    # the enable* switches are integers, as RBD Constraint Properties writes them: Bullet ignores float ones (written as
    # floats, the angular spring and plasticity were off and the wound ledgers never bent)
    handles.update({k: geo.addAttrib(hou.attribType.Prim, k, 0 if k.startswith("enable") else 0.0)
                    for k in list(numbers) + list(soft)})
    handles["propagationiterations"] = geo.addAttrib(hou.attribType.Prim, "propagationiterations", 1)
    inner = inner if inner is not None else [False] * len(a)
    for i, j, p, bends in zip(a, b, points, inner):
        line = geo.createPolygon(is_closed=False)
        for piece in (i, j):
            point = geo.createPoint()
            point.setPosition(hou.Vector3(*map(float, p)))
            point.setAttribValue(name, names[piece])
            line.addVertex(point)
        values = {**strings, **numbers, "propagationiterations": 1}
        w = [x["bullet"] for x in (weakness(weak, names[i]), weakness(weak, names[j])) if x is not None]
        if w and not bends:
            values["strength"] = float(min(w))
        if bends and int(bends) == 3:   # a joint inside a part that fractures: glue that goes for good
            values["strength"] = bend_settings(bend, 3)[0]
        elif bends:
            strength, _, attribs = bend_settings(bend, int(bends))
            values.update({k: int(x) if k.startswith("enable") else float(x) for k, x in attribs.items()}, strength=strength,
                          next_constraint_name="Soft", next_constraint_type="all")
            if int(bends) == 2 and bend.get("wrap", {}).get("soft_from_start"):
                # a wound part's joints are Soft from the start: glued pieces move as one in Bullet and its glue breaks
                # only by hits, so the field could never bend the part (configs/phase4_scaffolding_belts_alone.yaml)
                values.update(constraint_name="Soft", strength=-1.0, next_constraint_name="")
        for k, value in values.items():
            line.setAttribValue(handles[k], value)
    return geo


def magnet_vex(keys):
    """POP Wrangle code that gives Bullet's pieces RODEO's field (rodeo/constraints/field.py): each substep, the
    capped pull toward the target (point attribute `field_c`, one per key) changes v, and drag slows v and w."""
    def floats(name, values):
        return "float %s[] = array(%s);" % (name, ", ".join("%.9g" % min(float(x), 1e30) for x in values))
    keys = [dict(k) for k in keys]
    for k in keys:
        k.setdefault("ramp", 0.0), k.setdefault("omega", 4.0), k.setdefault("max_accel", 1e30), k.setdefault("drag", 0.0)
        k["target"] = "off" if k.get("target", "off") is False else k.get("target", "off")    # YAML: bare off is false
    keys.sort(key=lambda k: float(k["start"]))
    lines = [floats("S", [k["start"] for k in keys]), floats("R", [k["ramp"] for k in keys]),
             floats("K", [float(k["omega"]) ** 2 if k["target"] != "off" else 0.0 for k in keys]),
             floats("A", [k["max_accel"] for k in keys]), floats("G", [k["drag"] for k in keys]),
             "int H[] = array(%s);" % ", ".join("1" if k["target"] != "off" else "0" for k in keys)]
    return "\n".join(lines) + """
float C[] = f[]@field_c;
float t = @Time + @TimeInc;
int i = -1;
for (int j = 0; j < len(S); j++) if (S[j] <= t + 1e-9) i = j;
if (i >= 0) {
    float w = R[i] > 0 ? smooth(0.0, 1.0, (t - S[i]) / R[i]) : 1.0;
    vector c1 = set(C[3*i], C[3*i+1], C[3*i+2]);
    vector c0 = c1; float k0 = 0; float a0 = 1e30; float g0 = 0; int h0 = 0;
    if (i > 0) { c0 = set(C[3*i-3], C[3*i-2], C[3*i-1]); h0 = H[i-1]; k0 = K[i-1]; a0 = A[i-1]; g0 = G[i-1]; }
    vector c = (H[i] && h0) ? lerp(c0, c1, w) : (H[i] ? c1 : c0);
    float k = lerp(k0, K[i], w);
    float a = H[i] ? A[i] : a0;
    float g = lerp(g0, G[i], w);
    vector d = @P - c;
    float inv = (k > 0 && a < 1e29) ? k / a : 0;
    v@v += -k * d / sqrt(1 + dot(d, d) * inv * inv) * @TimeInc;
    float damp = exp(-g * @TimeInc);
    v@v *= damp;
    v@w *= damp;
}
"""


def magnet(solver, keys):
    """Unlock the RBD Bullet Solver and add a POP Wrangle with the field to its DOP network, where its own guide
    wrangle goes (a solver input of the rigid body solver, run every substep)."""
    solver.allowEditingOfContents()
    dop = solver.node("dopnet")
    wrangle = dop.createNode("popwrangle", "magnet")
    wrangle.parm("snippet").set(magnet_vex(keys))
    merge = dop.node("merge5")
    merge.setNextInput(wrangle)


def next_stage(obj, solver, at, keys, parms, tag, constraints):
    """A second solver that goes on from `solver`'s state at frame `at` (Time Shift of its pieces and constraints),
    with the constraint geometry `constraints(shifted pieces, shifted constraints)` returns: the way an artist
    changes a Bullet sim's constraints at a set time. Returns the new solver."""
    shifted = []
    for output in (0, 1):
        ts = obj.createNode("timeshift", "%s_state_%d" % (tag, output))
        ts.setInput(0, solver, output)
        ts.parm("frame").deleteAllKeyframes()
        ts.parm("frame").set(at)
        shifted.append(ts)
    second = obj.createNode("rbdbulletsolver", "bullet_" + tag)
    second.setInput(0, shifted[0])
    second.setInput(1, constraints(*shifted))
    second.setParms({**parms, "startframe": at})
    if keys:
        magnet(second, keys)
    return second


def weld_constraints(obj, weld):
    """Weld on contact: the constraints still there plus glue between every two pieces that touch (Connect Adjacent
    Pieces from surface points within `bullet_reach`)."""
    def build(pieces, constraints):
        unpack = obj.createNode("unpack", "weld_unpack")
        unpack.setInput(0, pieces)
        unpack.parm("transfer_attributes").set("name")
        touch = obj.createNode("connectadjacentpieces", "weld_touching")
        touch.setInput(0, unpack)
        touch.setParms({"connecttype": 1, "pieceattrib": "name",
                        "nptsperarea": float(weld.get("bullet_points_per_area", 400.0)),
                        "searchradius": float(weld.get("bullet_reach", 0.02)), "useconeangle": 0,
                        "maxconnections": int(weld.get("bullet_connections", 1))})
        mark = obj.createNode("attribwrangle", "weld_glue")
        mark.setInput(0, touch)
        mark.parm("class").set("primitive")
        mark.parm("snippet").set('s@constraint_name = "Glue"; s@constraint_type = "all"; s@next_constraint_name = ""; '
                                 'f@strength = %r; f@impulse_halflife = 0.1; f@propagate_rate = 0; '
                                 'i@propagationiterations = 1;' % float(weld.get("bullet_strength", -1.0)))
        merge = obj.createNode("merge", "weld_constraints")
        merge.setInput(0, constraints)
        merge.setInput(1, mark)
        return merge
    return build


def release_constraints(obj, release):
    """Release at a set time: every constraint between two pieces whose names match `pieces` goes as if it broke
    (as RODEO's `rodeo.constraints.switch.Release`): its successor (next_constraint_name, a Soft constraint) takes
    over, and one without is removed. Glue only, as RODEO releases rows of its glue set: a successor already in place
    (glue that broke before) stays. With `within` (a regex), only those whose two names are the same with it taken
    off: joints inside one cut part."""
    pattern = json.dumps(release["pieces"].replace("\\d", "[0-9]"))      # VEX's re_match did not take \d here
    within = json.dumps(release.get("within", "").replace("\\d", "[0-9]") + "$")
    def build(pieces, constraints):
        soften = obj.createNode("attribwrangle", "release_soften")
        soften.setInput(0, constraints)
        soften.parm("class").set("primitive")
        soften.parm("snippet").set(
            'int pts[] = primpoints(0, @primnum);\n'
            'string a = point(0, "name", pts[0]), b = point(0, "name", pts[1]);\n'
            'int same = %d ? re_replace(%s, "", a) == re_replace(%s, "", b) : 1;\n'
            'if (s@constraint_name == "Glue" && same && re_match(%s, a) && re_match(%s, b)) {\n'
            '    if (s@next_constraint_name != "") { s@constraint_name = s@next_constraint_name; s@next_constraint_name = ""; }\n'
            '    else removeprim(0, @primnum, 1);\n}'
            % (int(bool(release.get("within"))), within, within, pattern, pattern))
        return soften
    return build


def record_stages(solvers, starts, scene, stem, frames, report):
    """`record_bullet` for a chain of solvers (`next_stage`): each frame from the last solver started at or before it
    (`starts`, frames); broken: constraints gone within each solver's frames; added: constraints each stage brought."""
    first = solvers[0]
    start = int(first.evalParm("startframe"))
    names = [str(n) for n in scene["names"]]
    com = np.array([volume_centre(scene["points"], scene["triangles"][scene["point_piece"][scene["triangles"][:, 0]] == b])
                    for b in range(len(names))])
    hou.setFrame(start)
    P0, M0 = piece_states(first.inputs()[0].geometry(), names)
    if np.abs(M0 - np.eye(3)).max() > 1e-6:
        raise RuntimeError("the packed pieces carry a transform at the start; the rollout assumes they do not")
    p, A, seconds = [], [], 0.0
    for frame in range(start, start + frames + 1):
        node = solvers[max(k for k, f in enumerate(starts) if f <= frame)]
        t = time.perf_counter()
        hou.setFrame(frame)
        g = node.geometry(0)
        seconds += time.perf_counter() - t
        if node.errors():
            raise RuntimeError("%s" % (node.errors(),))
        P, M = piece_states(g, names)
        p.append(P + np.einsum("bj,bjk->bk", com - P0, M))
        A.append(np.swapaxes(M, 1, 2))
    ends = starts[1:] + [start + frames]
    count = []
    for node, a, b in zip(solvers, starts, ends):
        hou.setFrame(a)
        n0 = len(node.geometry(1).prims())
        hou.setFrame(b)
        count.append((n0, len(node.geometry(1).prims())))
    broken = sum(n0 - n1 for n0, n1 in count)
    added = [count[k][0] - count[k - 1][1] for k in range(1, len(count))]
    stem = Path(stem)
    np.savez_compressed(stem.with_suffix(".npz"), names=np.array(names), p=np.array(p), A=np.array(A), com_rest=com,
                        rest_points=scene["points"], faces=scene["triangles"], vertex_body=scene["point_piece"],
                        dt=1.0 / float(scene["fps"]), fps=float(scene["fps"]), meta=np.array("{'solver': 'bullet'}"))
    report = {"solver": "bullet", "start_frame": start, "frames": frames, "seconds": seconds, "stage_frames": starts[1:],
              "added": added, "broken": broken, "houdini": hou.applicationVersionString(), **report}
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    print("bullet: %d frames in %.1f s, %d constraints broken, stages at frames %s added %s" % (
        frames, seconds, broken, starts[1:], added), flush=True)
    return report


def swap_surfaces(scene, parts):
    """`scene` with each piece's surface taken from `parts` (same names), as one arrays dict."""
    found = {str(n): b for b, n in enumerate(parts["names"])}
    points, triangles, point_piece, offset = [], [], [], 0
    for b, n in enumerate(scene["names"]):
        source, k = (parts, found[str(n)]) if str(n) in found else (scene, b)
        mine = source["point_piece"] == k
        index = np.cumsum(mine) - 1
        points.append(source["points"][mine])
        triangles.append(index[source["triangles"][mine[source["triangles"][:, 0]]]] + offset)
        point_piece.append(np.full(int(mine.sum()), b))
        offset += int(mine.sum())
    return dict(scene, points=np.concatenate(points), triangles=np.concatenate(triangles), point_piece=np.concatenate(point_piece))


def main():
    prep_path, settings_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
    with np.load(prep_path, allow_pickle=False) as f:
        prep = {k: f[k] for k in f.files}
    settings = json.loads(Path(settings_path).read_text())
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(float(settings["fps"]))
    names = [str(n) for n in prep["names"]]
    density, v, active = list(prep["density"]), [x for x in prep["v"]], list(prep["active"])
    a, b, cpoint = list(prep["c_a"]), list(prep["c_b"]), prep["c_point"]
    inner = list(prep["c_inner"]) if "c_inner" in prep else [False] * len(a)
    area = list(prep["c_area"]) if "c_area" in prep else [np.nan] * len(a)
    bend = settings.get("bend")
    snap = settings.get("snap")

    def flat_geometry(points, triangles, point_piece):
        flat = hou.Geometry()
        for i, n in enumerate(names):
            mine = point_piece == i
            index = np.cumsum(mine) - 1
            geo = piece_geometry(points[mine], index[triangles[mine[triangles[:, 0]]]], n)
            if snap and n in snap["pieces"]:
                for half in snapped(geo, n, snap["height"]):
                    flat.merge(half)
                continue
            flat.merge(geo)
        return flat
    flat = flat_geometry(prep["points"], prep["triangles"], prep["point_piece"])
    contact = flat_geometry(prep["proxy_points"], prep["proxy_triangles"], prep["proxy_point_piece"])
    density_rodeo = list(prep["density_rodeo"])
    for piece in (snap["pieces"] if snap else ()):
        i = names.index(piece)
        names[i] = piece + "_lo"
        names.append(piece + "_hi")
        density.append(density[i])
        density_rodeo.append(density_rodeo[i])
        active.append(1)
        v[i] = np.array(snap["velocity"], float)
        v.append(np.zeros(3))
        hi = len(names) - 1
        for k in range(len(a)):
            if cpoint[k][1] > snap["height"]:
                a[k] = hi if a[k] == i else a[k]
                b[k] = hi if b[k] == i else b[k]
        if snap.get("free_lower"):             # the stub is knocked out: none of its joints hold it
            keep = [k for k in range(len(a)) if i not in (a[k], b[k])]
            a, b, cpoint = [a[k] for k in keep], [b[k] for k in keep], cpoint[keep]
            inner, area = [inner[k] for k in keep], [area[k] for k in keep]
    pieces = packed(flat, names, density, v, active, settings["friction"])
    # Bullet collides with RODEO's contact shapes, one convex hull per connected part, at RODEO's masses
    bullet = settings["bullet"]
    collide = packed(contact, names, density_rodeo, v, active, settings["friction"], bullet["attribs"])
    field = settings.get("field")
    if field:                           # each piece's targets, one per key, for the solver's magnet wrangle
        index = {n: i for i, n in enumerate(names)}
        attrib = collide.addArrayAttrib(hou.attribType.Point, "field_c", hou.attribData.Float, 3)
        for point in collide.points():
            i = index[point.stringAttribValue("name")]
            row = [x for t in field["targets"] for x in (t[i] if t is not None else (0.0, 0.0, 0.0))]
            point.setAttribValue(attrib, row)
    glue = glue_geometry(names, a, b, cpoint, bullet, inner, bend, settings.get("weak_joints"))
    files = {"pieces": out / "pieces.bgeo.sc", "glue": out / "glue.bgeo.sc"}
    collide.saveToFile(files["pieces"].as_posix())
    glue.saveToFile(files["glue"].as_posix())

    # the hip: what an artist would set up in Houdini, for Bullet and for the RODEO node
    obj = hou.node("/obj").createNode("geo", "scaffolding")
    read = {k: obj.createNode("file", k) for k in files}
    for k, path in files.items():
        read[k].parm("file").set("$HIP/" + path.name)
    solver = obj.createNode("rbdbulletsolver", "bullet")
    solver.setInput(0, read["pieces"])
    solver.setInput(1, read["glue"])
    solver.setParms({"startframe": 1, "useground": 1, **bullet["parms"]})
    if field:
        magnet(solver, field["keys"])
    # constraints changed at set times: each a solver that goes on from the last one's state
    stages = []
    releases = settings.get("release") or []
    for k, spec in enumerate([releases] if isinstance(releases, dict) else releases):
        # constraints between the named pieces go at spec["at"], as if they broke
        stages.append((spec["at"], "released%s" % (k or ""), release_constraints(obj, spec)))
    if settings.get("weld"):            # glue what touches at weld["at"]
        stages.append((settings["weld"]["at"], "welded", weld_constraints(obj, settings["weld"])))
    solvers, starts = [solver], [1]
    for at, tag, build in sorted(stages, key=lambda x: float(x[0])):
        frame = 1 + int(round(float(at) * hou.fps()))
        solvers.append(next_stage(obj, solvers[-1], frame, field["keys"] if field else None,
                                  {"useground": 1, **bullet["parms"]}, tag, build))
        starts.append(frame)
    shown = solver
    if len(solvers) > 1:
        shown = obj.createNode("switch", "bullet_shown")
        for k, node in enumerate(solvers):
            shown.setInput(k, node)
        shown.parm("input").setExpression(" + ".join("($F >= %d)" % f for f in starts[1:]))
    shown.setDisplayFlag(True)
    hou.playbar.setFrameRange(1, 1 + int(settings["frames"]))
    hou.hipFile.save((out / "scaffolding.hip").as_posix())

    # RODEO's scene: the pieces as they are (for the pictures), then each with convex parts; glue strength from the
    # config (`strength` here is Bullet's impulse)
    info = rodeo_scene.export(pieces, glue, out / "scene_pieces.npz", fps=hou.fps())
    with np.load(out / "scene_pieces.npz", allow_pickle=False) as f:
        plain = {k: f[k] for k in f.files}
    # glue strength factor per joint (RODEO's force glue): the largest factor whose name prefix one of its two parts
    # has, else 1
    factors = settings.get("joint_strength", {})
    def factor(n):
        return max([f for prefix, f in factors.items() if n.startswith(prefix)], default=1.0)
    order = [str(n) for n in plain["names"]]
    plain["c_strength"] = np.array([max(factor(order[i]), factor(order[j])) for i, j in zip(plain["c_a"], plain["c_b"])], float)
    weak = settings.get("weak_joints", {})     # joints of weak parts: the smaller of their factors
    for row, (i, j) in enumerate(zip(plain["c_a"], plain["c_b"])):
        w = [x["strength"] for x in (weakness(weak, order[i]), weakness(weak, order[j])) if x is not None]
        if w:
            plain["c_strength"][row] = min(w)
    if bend:                            # joints inside a cut part (the glue that turns soft): their own factor
        if info["constraints_skipped"] or len(plain["c_a"]) != len(inner):
            raise RuntimeError("the exported glue is not the glue made here, one for one")
        for code in set(int(x) for x in inner) - {0}:   # the export keeps the glue lines' order
            plain["c_strength"][np.asarray(inner) == code] = bend_settings(bend, code)[1]
        plain["c_area"] = np.asarray(area, np.float64)  # joints between cut parts: the uncut pair's area
    np.savez_compressed(out / "scene_pieces.npz", **plain)
    rodeo = swap_surfaces(plain, rodeo_scene.gather_pieces(contact))
    order = [str(n) for n in plain["names"]]
    rodeo["density"] = np.array([density_rodeo[names.index(n)] for n in order])
    np.savez_compressed(out / "scene.npz", **rodeo)
    print("scene:", info, flush=True)
    if settings.get("bullet_run", True):
        with np.load(out / "scene_pieces.npz", allow_pickle=False) as f:
            scene = {k: f[k] for k in f.files}
        report = {"hip": str(out / "scaffolding.hip"), "scene": info}
        if len(solvers) > 1:
            record_stages(solvers, starts, scene, out / "bullet", int(settings["frames"]), report)
        else:
            record_bullet(solver, scene, out / "bullet", int(settings["frames"]), report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
