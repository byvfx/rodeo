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
from pathlib import Path

import hou
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tools" / "houdini"), str(REPO / "experiments")]

import rodeo_scene  # noqa: E402
from phase4_bending_hip import record_bullet  # noqa: E402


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


def glue_geometry(names, a, b, points, bullet):
    geo = hou.Geometry()
    name = geo.addAttrib(hou.attribType.Point, "name", "")
    strings = {"constraint_name": "Glue", "constraint_type": "all"}
    numbers = {"strength": bullet["glue_strength"], "impulse_halflife": bullet["glue_halflife"],
               "propagate_rate": bullet["glue_propagation"]}
    handles = {k: geo.addAttrib(hou.attribType.Prim, k, "") for k in strings}
    handles.update({k: geo.addAttrib(hou.attribType.Prim, k, 0.0) for k in numbers})
    handles["propagationiterations"] = geo.addAttrib(hou.attribType.Prim, "propagationiterations", 1)
    for i, j, p in zip(a, b, points):
        line = geo.createPolygon(is_closed=False)
        for piece in (i, j):
            point = geo.createPoint()
            point.setPosition(hou.Vector3(*map(float, p)))
            point.setAttribValue(name, names[piece])
            line.addVertex(point)
        for k, value in {**strings, **numbers, "propagationiterations": 1}.items():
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
    glue = glue_geometry(names, a, b, cpoint, bullet)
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
    solver.setDisplayFlag(True)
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
    np.savez_compressed(out / "scene_pieces.npz", **plain)
    rodeo = swap_surfaces(plain, rodeo_scene.gather_pieces(contact))
    order = [str(n) for n in plain["names"]]
    rodeo["density"] = np.array([density_rodeo[names.index(n)] for n in order])
    np.savez_compressed(out / "scene.npz", **rodeo)
    print("scene:", info, flush=True)
    if settings.get("bullet_run", True):
        with np.load(out / "scene_pieces.npz", allow_pickle=False) as f:
            scene = {k: f[k] for k in f.files}
        record_bullet(solver, scene, out / "bullet", int(settings["frames"]), {"hip": str(out / "scaffolding.hip"), "scene": info})
    return 0


if __name__ == "__main__":
    sys.exit(main())
