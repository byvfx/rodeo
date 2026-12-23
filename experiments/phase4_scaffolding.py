"""Phase 4: scaffolding collapses, RODEO against Houdini's RBD Bullet Solver (configs/phase4_scaffolding.yaml).

    python experiments/phase4_scaffolding.py --hython <hython.exe as WSL sees it> [--shots kick hit] [--no-bullet]
        [--no-rodeo] [--out results/<date>_phase4_scaffolding]

The user's scaffolding (assets/scaffolding, 165 parts) with stiff parts and glued joints. Here (WSL): the parts get unique
names and the density that gives each kind its real mass, the diagonals lose `shorten_diagonals` off each end (their ends
overlap), parts closer than `joint_reach` are glued at their closest points, each part gets a convex contact shape
(`proxy`: a standard's tube without its rosettes, a ledger's hull, a base jack's plate and screw; both solvers collide
with these, the pictures show the parts as they are), and each shot adds its trigger. Then
experiments/phase4_scaffolding_hip.py (Houdini's Python) builds <shot>/scaffolding.hip, cuts a snapping standard, writes
RODEO's scene and the pieces as they are, and records Bullet; RODEO solves the scene through the bridge
(tools/houdini/solve_scene.py), and both are rendered side by side. Outputs per shot: scene.npz, scene_pieces.npz,
bullet.npz/.json, rodeo.npz/.json, <shot>.mp4 and stills; metrics.json and summary.md in the output folder.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "experiments")]
from rodeo.constraints.field_keys import keys_from, targets as field_targets  # noqa: E402

SEGMENT = r"_s\d+"                     # the end of a segment's name: Ledger_012_s1 is segment 1 of Ledger_012


def read_obj(path):
    """[(object name, vertices (N,3), triangles (F,3))] in file order."""
    objects, verts, faces, current = [], [], {}, None
    for line in open(path):
        if line.startswith("o "):
            current = len(objects)
            objects.append(line[2:].strip())
            faces[current] = []
        elif line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            faces[current].append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    verts = np.array(verts)
    out = []
    for k, name in enumerate(objects):
        tri = np.array([[f[0], f[i], f[i + 1]] for f in faces[k] for i in range(1, len(f) - 1)])
        ids, local = np.unique(tri, return_inverse=True)
        out.append((name, verts[ids], local.reshape(-1, 3)))
    return out


def kind(name):
    """The part's kind from its name in the OBJ ("Ledger.012") or here ("Ledger_012", a segment "Ledger_012_s1")."""
    base = re.sub(r"[._]\d+$", "", re.sub(SEGMENT + "$", "", name))
    for prefix in ("Bracket_", "DiagFront", "DiagEnd", "Stair"):
        if base.startswith(prefix):
            return prefix.rstrip("_")
    return base


def shortened(v, by):
    """The part `by` shorter at each end along its longest axis, about its middle."""
    centre = v.mean(0)
    axis = np.linalg.svd(v - centre, full_matrices=False)[2][0]
    t = (v - centre) @ axis
    half = (t.max() - t.min()) / 2
    return v + np.outer(t * ((half - by) / half - 1.0), axis)


def hull(points):
    return trimesh.convex.convex_hull(points)


def proxy(name, mesh):
    """RODEO's contact shape for a part, as convex meshes: the part itself where it is convex; a standard's tube
    without its rosettes (their holes make a Convex Decomposition of slivers); a ledger's hull; a base jack's plate and
    screw. Bullet and the pictures keep the part as it is."""
    v, k = np.asarray(mesh.vertices), kind(name)
    if k == "Standard":                                    # vertical: the points within the tube's radius
        radial = np.linalg.norm((v - mesh.centroid)[:, [0, 2]], axis=1)
        return [hull(v[radial <= 0.0245 + 1e-4])]
    if k in ("Ledger", "LedgerBase"):
        return [hull(v)]
    if k == "BaseJack":
        radial = np.linalg.norm((v - mesh.centroid)[:, [0, 2]], axis=1)
        plate = v[:, 1] <= v[:, 1].min() + 0.012
        return [hull(v[plate]), hull(v[radial <= radial[~plate].min() + 0.02])]
    return [mesh]


def joints(meshes, reach):
    """(a, b, point) for every two parts closer than `reach`: one bond at the middle of their closest points."""
    samples = [np.vstack([m.vertices, trimesh.sample.sample_surface_even(m, 3000, seed=0)[0]]) for m in meshes]
    trees = [cKDTree(s) for s in samples]
    lo = np.array([m.bounds[0] for m in meshes]) - reach
    hi = np.array([m.bounds[1] for m in meshes]) + reach
    out = []
    for a in range(len(meshes)):
        for b in range(a + 1, len(meshes)):
            if not ((lo[a] <= hi[b]).all() and (lo[b] <= hi[a]).all()):
                continue
            d, j = trees[b].query(samples[a], distance_upper_bound=reach)
            if np.isfinite(d).any():
                i = int(np.argmin(d))
                out.append((a, b, (samples[a][i] + samples[b][j[i]]) / 2))
    return out


def axis_of(v):
    """(centre, unit axis) of a part's longest direction."""
    centre = v.mean(0)
    return centre, np.linalg.svd(v - centre, full_matrices=False)[2][0]


def clipped(v, t, faces, lo, hi):
    """The triangles (vertices v, heights t along the cut axis) clipped to lo ≤ t ≤ hi, as a mesh (None if empty)."""
    out = []
    for face in faces:
        poly = [(v[k], t[k]) for k in face]
        for plane, keep in ((lo, 1.0), (hi, -1.0)):
            if not np.isfinite(plane) or not poly:
                continue
            new = []
            for (p, tp), (q, tq) in zip(poly, poly[1:] + poly[:1]):
                inside_p, inside_q = keep * (tp - plane) >= 0, keep * (tq - plane) >= 0
                if inside_p:
                    new.append((p, tp))
                if inside_p != inside_q:
                    f = (plane - tp) / (tq - tp)
                    new.append((p + f * (q - p), plane))
            poly = new
        out += [[poly[0][0], poly[i][0], poly[i + 1][0]] for i in range(1, len(poly) - 1)]
    if not out:
        return None
    tri = np.array(out)
    return trimesh.Trimesh(tri.reshape(-1, 3), np.arange(3 * len(tri)).reshape(-1, 3), process=False)


def cut(mesh, centre, axis, lo, hi, convex=False):
    """The part of `mesh` between lo ≤ (x − centre)·axis ≤ hi (None if nothing is left). `convex` (a convex contact
    shape): closed, the hull of its points in the slab and where its edges cross the two planes. Else (as modelled,
    for the pictures): its triangles clipped to the slab, open at the cut."""
    v = np.asarray(mesh.vertices)
    t = (v - centre) @ axis
    if not convex:
        return clipped(v, t, mesh.faces, lo, hi)
    points = [v[(t >= lo) & (t <= hi)]]
    e = mesh.edges_unique
    for plane in (lo, hi):
        if np.isfinite(plane):
            ta, tb = t[e[:, 0]], t[e[:, 1]]
            across = (ta - plane) * (tb - plane) < 0                # strictly: tb ≠ ta
            f = ((plane - ta) / (tb - ta))[across][:, None]
            points.append(v[e[across, 0]] * (1 - f) + v[e[across, 1]] * f)
    points = np.unique(np.round(np.vstack(points), 5), axis=0)      # an edge crossing at a corner: one point
    return hull(points) if len(points) >= 4 else None


def segmented(base, counts, wraps=(), wrap_segments=1, wrap_gap=0.0, fracture=None):
    """`base` (from `prepare`) with each part whose kind is in `counts` cut across its length into that many equal
    segments <name>_s0, _s1, …: its proxy cut the same way, each joint moved to the segment it is on, and one inner
    joint at the axis between neighbours. The parts named in `wraps` (wound into bands by the field) are cut into
    `wrap_segments`, `wrap_gap` apart, so that they can bend far without their ends meeting. Kinds in `fracture` are
    cut the same way, but their joints break for good (no Soft successor). Adds `inner` (one code per bond): 0 between
    parts, 1 inside a part, 2 inside a wrapped part, 3 inside a part that fractures; and `area` (one per bond): a joint between parts
    keeps the glue area of the uncut pair (the bridge's rule: smaller volume^(2/3), shared among the pair's joints), so
    that cutting a part does not weaken its joints to others (a 0.2 m wrapped segment's let its ledger fall in RODEO);
    nan inside a part (the bridge's rule, on the segments)."""
    names, meshes, proxies, density, density_rodeo = [], [], [], [], []
    first, cuts, code = {}, {}, {}
    for i, n in enumerate(base["names"]):
        wrapped = n in wraps
        breaks = kind(n) in (fracture or {})
        k = wrap_segments if wrapped else (fracture or {}).get(kind(n), 1) if breaks else counts.get(kind(n), 1)
        gap = wrap_gap if wrapped else 0.0
        code[i] = 2 if wrapped else 3 if breaks else 1
        first[i] = len(names)
        if k <= 1:
            for lst, key in ((names, "names"), (meshes, "meshes"), (proxies, "proxies"), (density, "density"),
                             (density_rodeo, "density_rodeo")):
                lst.append(base[key][i])
            continue
        hull_points = np.vstack([p.vertices for p in base["proxies"][i]])
        centre, axis = axis_of(hull_points)
        t = (hull_points - centre) @ axis
        edges = np.linspace(t.min(), t.max(), k + 1)
        cuts[i] = (centre, axis, edges[1:-1])
        bounds = [-np.inf, *edges[1:-1], np.inf]
        for j in range(k):
            lo, hi = bounds[j] + gap / 2, bounds[j + 1] - gap / 2
            parts = [c for c in (cut(p, centre, axis, lo, hi, convex=True) for p in base["proxies"][i]) if c is not None]
            names.append(f"{n}_s{j}")
            meshes.append(cut(base["meshes"][i], centre, axis, lo, hi))
            proxies.append(parts)
            density.append(base["density"][i])
            density_rodeo.append(base["density_rodeo"][i])

    def where(i, p):                         # the new index of part i's piece that holds point p
        if i not in cuts:
            return first[i]
        centre, axis, inner_cuts = cuts[i]
        return first[i] + int(np.searchsorted(inner_cuts, (p - centre) @ axis))
    volume = [sum(m.volume for m in parts) for parts in base["proxies"]]
    pairs = [tuple(sorted((a, b))) for a, b, _ in base["bonds"]]
    shared = {pair: pairs.count(pair) for pair in set(pairs)}
    area = [min(volume[a], volume[b]) ** (2.0 / 3.0) / shared[pair] for (a, b, _), pair in zip(base["bonds"], pairs)]
    bonds = [(where(a, p), where(b, p), p) for a, b, p in base["bonds"]]
    inner = [0] * len(bonds)
    for i, (centre, axis, inner_cuts) in cuts.items():
        for j, t in enumerate(inner_cuts):
            bonds.append((first[i] + j, first[i] + j + 1, centre + t * axis))
            inner.append(code[i])
            area.append(np.nan)
    return {"names": names, "meshes": meshes, "proxies": proxies, "density": density, "density_rodeo": density_rodeo,
            "v": [np.zeros(3)] * len(names), "active": [1] * len(names), "bonds": bonds, "inner": inner, "area": area}


def prepare(cfg):
    """The scaffolding as pieces and glue, before any shot: dict of arrays (the scene file's keys)."""
    s = cfg["scaffolding"]
    parts = read_obj(REPO / s["asset"])
    names, meshes, proxies, density, density_rodeo = [], [], [], [], []
    for name, v, f in parts:
        k = kind(name)
        if k.startswith("Diag"):
            v = shortened(v, s["shorten_diagonals"])
        mesh = trimesh.Trimesh(v, f, process=False)
        names.append(name.replace(".", "_"))
        meshes.append(mesh)
        proxies.append(proxy(name, mesh))
        density.append(s["masses"][k] / mesh.volume)
        density_rodeo.append(s["masses"][k] / sum(m.volume for m in proxies[-1]))
    bonds = joints(meshes, s["joint_reach"])
    base = {"names": names, "meshes": meshes, "proxies": proxies, "density": density, "density_rodeo": density_rodeo,
            "v": [np.zeros(3)] * len(names), "active": [1] * len(names), "bonds": bonds, "inner": [0] * len(bonds),
            "area": [np.nan] * len(bonds)}
    if s.get("bend"):                    # tubes cut into segments that bend at plastic joints
        bend = s["bend"]
        wraps = {w["part"] for shot in s["shots"].values() for k in shot.get("field", {}).get("keys", [])
                 for w in k.get("wraps", [])}
        wrap = bend.get("wrap", {})
        base = segmented(base, bend["segments"], wraps, int(wrap.get("segments", 1)), float(wrap.get("gap", 0.0)),
                         bend.get("fracture", {}).get("segments"))
    return base


def shot_scene(base, spec):
    """The scaffolding with one shot's trigger: arrays for the scene file, and what Houdini must still do (a snap)."""
    names, meshes, proxies = list(base["names"]), list(base["meshes"]), list(base["proxies"])
    density_rodeo = list(base["density_rodeo"])
    density, v, active, bonds = list(base["density"]), [x.copy() for x in base["v"]], list(base["active"]), list(base["bonds"])
    inner, area = list(base["inner"]), list(base["area"])
    extra = {}
    if "keep" in spec:                  # only the parts whose names match (a test of a few parts on their own)
        kept = [i for i, n in enumerate(names) if re.fullmatch(spec["keep"], n)]
        new = {i: k for k, i in enumerate(kept)}
        names, meshes, proxies, density_rodeo, density, v, active = (
            [lst[i] for i in kept] for lst in (names, meshes, proxies, density_rodeo, density, v, active))
        rows = [k for k, b in enumerate(bonds) if b[0] in new and b[1] in new]
        bonds = [(new[bonds[k][0]], new[bonds[k][1]], bonds[k][2]) for k in rows]
        inner, area = [inner[k] for k in rows], [area[k] for k in rows]
        extra["kept"] = len(kept)
    if "kick" in spec:
        kick = spec["kick"]
        chosen = {i for i, n in enumerate(names) if kind(n) == kick["kind"] and meshes[i].centroid[2] > kick["z_above"]}
        for i in chosen:
            v[i] = np.array(kick["velocity"], float)
        keep = [k for k, b in enumerate(bonds) if b[0] not in chosen and b[1] not in chosen]
        bonds, inner, area = [bonds[k] for k in keep], [inner[k] for k in keep], [area[k] for k in keep]
        extra["kicked"] = sorted(names[i] for i in chosen)
    if "block" in spec:
        block = spec["block"]
        top = max(m.bounds[1][1] for n, m in zip(names, meshes) if kind(n) == "Plank")
        size = np.array(block["size"], float)
        centre = np.array([block["centre"][0], top + block["above_top"] + size[1] / 2, block["centre"][2]])
        mesh = trimesh.creation.box(size, trimesh.transformations.translation_matrix(centre))
        names.append("impactor")
        meshes.append(mesh)
        proxies.append([mesh])
        density.append(block["mass"] / mesh.volume)
        density_rodeo.append(block["mass"] / mesh.volume)
        v.append(np.array(block["velocity"], float))
        active.append(1)
        extra["impactor_bottom"] = float(centre[1] - size[1] / 2)
    if "field" in spec:                 # the magneto shot: every piece pulled toward keyed targets
        field = spec["field"]
        keys = keys_from(field["keys"])
        seed = int(field.get("seed", 0))
        starts = [centre_of_mass(ps) for ps in proxies]
        group = SEGMENT if any(inner) else None       # a cut part's segments share their targets
        found = field_targets(keys, names, starts, seed, group)
        extra["field"] = {"keys": field["keys"], "seed": seed, "group": group,
                          "targets": [None if t is None else t.tolist() for t in found]}
    if "snap" in spec:
        snap = spec["snap"]
        standards = [i for i, n in enumerate(names) if kind(n) == "Standard"]
        near = np.atleast_2d(np.array(snap["near"], float))          # one point, or one per standard to cut
        chosen = [min(standards, key=lambda i: np.linalg.norm(meshes[i].centroid - x)) for x in near]
        extra["snap"] = {"pieces": [names[i] for i in chosen], "height": float(snap["height"]),
                         "velocity": list(map(float, snap["velocity"])), "free_lower": bool(snap.get("free_lower", False))}
    def flat(shapes):
        points, triangles, point_piece, offset = [], [], [], 0
        for b, ms in enumerate(shapes):
            for m in ms:
                points.append(np.asarray(m.vertices))
                triangles.append(np.asarray(m.faces) + offset)
                point_piece.append(np.full(len(m.vertices), b))
                offset += len(m.vertices)
        return np.concatenate(points), np.concatenate(triangles), np.concatenate(point_piece)
    points, triangles, point_piece = flat([[m] for m in meshes])
    proxy_points, proxy_triangles, proxy_point_piece = flat(proxies)
    arrays = dict(names=np.array(names), points=points, triangles=triangles, point_piece=point_piece,
                  proxy_points=proxy_points, proxy_triangles=proxy_triangles, proxy_point_piece=proxy_point_piece,
                  density_rodeo=np.array(density_rodeo), active=np.array(active), density=np.array(density),
                  v=np.array(v), w=np.zeros((len(names), 3)),
                  c_a=np.array([b[0] for b in bonds]), c_b=np.array([b[1] for b in bonds]),
                  c_point=np.array([b[2] for b in bonds]), c_inner=np.array(inner, np.int64),
                  c_area=np.array(area, np.float64))
    return arrays, extra


def centre_of_mass(parts):
    """Centre of mass (3,) of a piece's contact shape: its convex parts, by volume (where RODEO's pieces start)."""
    volume = np.array([m.volume for m in parts])
    return (np.array([m.center_mass for m in parts]) * volume[:, None]).sum(0) / volume.sum()


def windows(path):
    return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()


def bridge_config(cfg, out):
    """configs/phase4_houdini.yaml with this config's bridge settings over it, without the `scaffolding` section."""
    merged = yaml.safe_load((REPO / "configs/phase4_houdini.yaml").read_text())

    def deep(into, new):
        for k, val in new.items():
            if isinstance(val, dict) and isinstance(into.get(k), dict):
                deep(into[k], val)
            else:
                into[k] = copy.deepcopy(val)
    deep(merged, {k: val for k, val in cfg.items() if k != "scaffolding"})
    path = out / "bridge.yaml"
    path.write_text(yaml.safe_dump(merged, sort_keys=False))
    return path


CAMERA = [(19.0, 13.0, 19.0), (3.9, 1.5, 1.5), (0, 1, 0)]
STILLS = (0, 12, 24, 48, 120)


def render(folder, shot, camera=None, stills=None):
    """`camera` and `stills` (frames): the config's `scaffolding.camera` and `scaffolding.stills`, else the defaults."""
    from phase4_bullet_ab import side_by_side
    from rodeo.io.scene import load_scene
    runs = [(label, folder / f) for label, f in (("Bullet", "bullet.npz"), ("RODEO", "rodeo.npz")) if (folder / f).exists()]
    if runs:
        side_by_side(load_scene(folder / "scene_pieces.npz"), runs, folder / f"{shot}.mp4",
                     [tuple(map(float, c)) for c in (camera or CAMERA)], stills=tuple(stills or STILLS),
                     dark="impactor" if shot == "hit" else None, ground_centre=(3.9, 0, -0.6), ground_size=24)


def summarize(cfg, out, shots):
    rows, metrics = [], {}
    for shot in shots:
        folder = out / shot
        entry = {}
        for solver, name in (("rodeo", "rodeo.npz.json"), ("bullet", "bullet.json")):
            if (folder / name).exists():
                entry[solver] = json.loads((folder / name).read_text())
        if (folder / "shot.json").exists():
            entry["shot"] = json.loads((folder / "shot.json").read_text())
        metrics[shot] = entry
        r, b = entry.get("rodeo", {}), entry.get("bullet", {})
        rows.append(f"| {shot} | {r.get('pieces', '')} | {r.get('constraints', '')} | {r.get('broken', '')} | "
                    f"{r.get('ms_per_step_mean') or 0:.0f} | {r.get('steps_not_converged', '')} | "
                    f"{r.get('penetration_mm_max', '')} | {b.get('broken', '')} | {b.get('seconds', 0):.1f} |")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    gpu = next((m["rodeo"]["gpu"] for m in metrics.values() if "rodeo" in m), "")
    text = [f"# Scaffolding collapses ({date.today()})", "", f"Config `configs/{cfg['name']}.yaml`; RODEO on {gpu}; "
            "Bullet in Houdini on the CPU.", "",
            "| shot | pieces | bonds | RODEO broken | ms/step | steps not converged | overlap mm | Bullet broken | Bullet s |",
            "|---|---|---|---|---|---|---|---|---|", *rows]
    (out / "summary.md").write_text("\n".join(text) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase4_scaffolding.yaml")
    ap.add_argument("--hython", required=True)
    ap.add_argument("--shots", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-bullet", action="store_true")
    ap.add_argument("--no-rodeo", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="only render and summarize the shots already solved")
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())
    out = REPO / (args.out or f"results/{date.today()}_{cfg['name']}")
    out.mkdir(parents=True, exist_ok=True)
    s = cfg["scaffolding"]
    shots = args.shots or list(s["shots"])
    if args.render_only:
        for shot in shots:
            render(out / shot, shot, s.get("camera"), s.get("stills"))
        summarize(cfg, out, shots)
        print((out / "summary.md").read_text())
        return 0
    base = prepare(cfg)
    print(f"{len(base['names'])} parts, {len(base['bonds'])} joints", flush=True)
    config = bridge_config(cfg, out)
    for shot in shots:
        folder = out / shot
        folder.mkdir(exist_ok=True)
        arrays, extra = shot_scene(base, s["shots"][shot])
        np.savez_compressed(folder / "prep.npz", **arrays)
        bullet = {**s["bullet"], **s["shots"][shot].get("bullet", {})}
        settings = {"frames": cfg["frames"], "fps": 24.0, "bullet": bullet,
                    "friction": cfg["contact"]["friction"], "bullet_run": not args.no_bullet,
                    "joint_strength": s.get("joint_strength", {}), "weak_joints": s.get("weak_joints", {}), "bend": s.get("bend"), "weld": cfg.get("weld"), "release": cfg.get("release"), **extra}
        (folder / "shot.json").write_text(json.dumps({"shot": shot, **settings}, indent=1))
        subprocess.run([args.hython, windows(REPO / "experiments/phase4_scaffolding_hip.py"), windows(folder / "prep.npz"),
                        windows(folder / "shot.json"), windows(folder)], cwd=REPO, check=True)
        shot_config = config
        if "field" in extra:            # this shot's field goes to the bridge with the rest of the settings
            merged = yaml.safe_load(config.read_text())
            merged["field"] = {k: extra["field"][k] for k in ("keys", "seed", "group") if extra["field"][k] is not None}
            shot_config = folder / "bridge.yaml"
            shot_config.write_text(yaml.safe_dump(merged, sort_keys=False))
        if not args.no_rodeo:
            subprocess.run([sys.executable, str(REPO / "tools/houdini/solve_scene.py"), str(folder / "scene.npz"),
                            str(folder / "rodeo.npz"), "--config", str(shot_config)], cwd=REPO, check=True)
        render(folder, shot, s.get("camera"), s.get("stills"))
    summarize(cfg, out, shots)
    print((out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
