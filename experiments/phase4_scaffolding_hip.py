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
    """(Bullet glue strength, RODEO strength factor, Soft attributes) for joints of `code` (1: inside a cut part, 2:
    inside a wrapped one, whose bend["wrap"] settings go over bend's)."""
    over = bend.get("wrap", {}) if code == 2 else {}
    soft = dict(bend.get("soft", {}), **over.get("soft", {}), restlength=0.0)
    return (float(over.get("bullet_glue_strength", bend["bullet_glue_strength"])),
            float(over.get("strength", bend["strength"])), soft)


def glue_geometry(names, a, b, points, bullet, inner=None, bend=None):
    """Glue lines between pieces. With `bend`, the `inner` ones (codes 1 and 2: joints inside a cut part) are glue at
    `bend_settings`' Bullet strength that turns into a Soft constraint with its attributes where it breaks, as RBD
    Constraint Properties writes them (next_constraint_name Soft)."""
    geo = hou.Geometry()
    name = geo.addAttrib(hou.attribType.Point, "name", "")
    soft = {k: 0.0 for code in (1, 2) for k in (bend_settings(bend, code)[2] if bend else {})}
    strings = {"constraint_name": "Glue", "constraint_type": "all"}
    numbers = {"strength": bullet["glue_strength"], "impulse_halflife": bullet["glue_halflife"],
               "propagate_rate": bullet["glue_propagation"]}
    handles = {k: geo.addAttrib(hou.attribType.Prim, k, "") for k in list(strings) + ["next_constraint_name",
                                                                                       "next_constraint_type"]}
    handles.update({k: geo.addAttrib(hou.attribType.Prim, k, 0.0) for k in list(numbers) + list(soft)})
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
        if bends:
            strength, _, attribs = bend_settings(bend, int(bends))
            values.update({k: float(x) for k, x in attribs.items()}, strength=strength,
                          next_constraint_name="Soft", next_constraint_type="all")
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


def weld_stage(obj, solver, weld, keys, parms):
    """Bullet's weld on contact, as an artist would set it up: at frame `at` the first solver's pieces (Time Shift)
    get glue between every two that touch (Connect Adjacent Pieces from surface points within `bullet_reach`), added
    to the constraints still there, and a second solver goes on from that state. (start frame of the second, its
    solver, a Switch that shows the first before it and the second from it on)."""
    at = 1 + int(round(float(weld["at"]) * hou.fps()))
    shifted = []
    for output in (0, 1):
        ts = obj.createNode("timeshift", "weld_state_%d" % output)
        ts.setInput(0, solver, output)
        ts.parm("frame").deleteAllKeyframes()
        ts.parm("frame").set(at)
        shifted.append(ts)
    unpack = obj.createNode("unpack", "weld_unpack")
    unpack.setInput(0, shifted[0])
    unpack.parm("transfer_attributes").set("name")
    touch = obj.createNode("connectadjacentpieces", "weld_touching")
    touch.setInput(0, unpack)
    touch.setParms({"connecttype": 1, "pieceattrib": "name", "nptsperarea": float(weld.get("bullet_points_per_area", 400.0)),
                    "searchradius": float(weld.get("bullet_reach", 0.02)), "useconeangle": 0,
                    "maxconnections": int(weld.get("bullet_connections", 1))})
    mark = obj.createNode("attribwrangle", "weld_glue")
    mark.setInput(0, touch)
    mark.parm("class").set("primitive")
    mark.parm("snippet").set('s@constraint_name = "Glue"; s@constraint_type = "all"; s@next_constraint_name = ""; '
                             'f@strength = %r; f@impulse_halflife = 0.1; f@propagate_rate = 0; i@propagationiterations = 1;'
                             % float(weld.get("bullet_strength", -1.0)))
    merge = obj.createNode("merge", "weld_constraints")
    merge.setInput(0, shifted[1])
    merge.setInput(1, mark)
    second = obj.createNode("rbdbulletsolver", "bullet_welded")
    second.setInput(0, shifted[0])
    second.setInput(1, merge)
    second.setParms({**parms, "startframe": at})
    if keys:
        magnet(second, keys)
    show = obj.createNode("switch", "bullet_shown")
    show.setInput(0, solver)
    show.setInput(1, second)
    show.parm("input").setExpression("$F >= %d" % at)
    return at, second, show


def record_welded(first, second, at, scene, stem, frames, report):
    """`record_bullet` for the two solvers of `weld_stage`: frames before `at` from the first, from `at` on (where
    the second starts, in the first's state) from the second; broken: constraints gone in each."""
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
        node = first if frame < at else second
        t = time.perf_counter()
        hou.setFrame(frame)
        g = node.geometry(0)
        seconds += time.perf_counter() - t
        if node.errors():
            raise RuntimeError("%s" % (node.errors(),))
        P, M = piece_states(g, names)
        p.append(P + np.einsum("bj,bjk->bk", com - P0, M))
        A.append(np.swapaxes(M, 1, 2))
    count = {}
    for key, node, frame in (("first_start", first, start), ("first_at", first, at), ("second_at", second, at),
                             ("second_end", second, start + frames)):
        hou.setFrame(frame)
        count[key] = len(node.geometry(1).prims())
    welded = count["second_at"] - count["first_at"]
    broken = (count["first_start"] - count["first_at"]) + (count["second_at"] - count["second_end"])
    stem = Path(stem)
    np.savez_compressed(stem.with_suffix(".npz"), names=np.array(names), p=np.array(p), A=np.array(A), com_rest=com,
                        rest_points=scene["points"], faces=scene["triangles"], vertex_body=scene["point_piece"],
                        dt=1.0 / float(scene["fps"]), fps=float(scene["fps"]), meta=np.array("{'solver': 'bullet'}"))
    report = {"solver": "bullet", "start_frame": start, "frames": frames, "seconds": seconds, "weld_frame": at,
              "welded": welded, "broken": broken, "houdini": hou.applicationVersionString(), **report}
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    print("bullet: %d frames in %.1f s, %d constraints broken, %d welded at frame %d" % (frames, seconds, broken, welded, at),
          flush=True)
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
    glue = glue_geometry(names, a, b, cpoint, bullet, inner, bend)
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
    weld = settings.get("weld")
    shown, welded = solver, None
    if weld:                            # glue what touches at weld["at"], then a second solver goes on
        at, welded, shown = weld_stage(obj, solver, weld, field["keys"] if field else None,
                                       {"useground": 1, **bullet["parms"]})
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
    if bend:                            # joints inside a cut part (the glue that turns soft): their own factor
        if info["constraints_skipped"] or len(plain["c_a"]) != len(inner):
            raise RuntimeError("the exported glue is not the glue made here, one for one")
        for code in (1, 2):             # the export keeps the glue lines' order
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
        if welded is not None:
            record_welded(solver, welded, at, scene, out / "bullet", int(settings["frames"]), report)
        else:
            record_bullet(solver, scene, out / "bullet", int(settings["frames"]), report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
