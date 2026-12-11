"""Print compact pivot tables of the Phase 0.3 sweep (failure mode, key numbers) from summary.json."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
variant = sys.argv[2] if len(sys.argv) > 2 else ""
rows = [r for r in json.loads((root / "summary.json").read_text()) if r.get("variant", "") == variant]
ABBR = {"ok": "OK", "touching": "touch", "creeping": "creep", "drifting": "drift", "collapse": "COLL", "explosion": "EXPL",
        "intersecting": "isect", "energy_gain": "E+", "deformed": "def", "nan": "NaN", "exception": "exc",
        "timeout": "T/O"}


def f(x, fmt):
    return "-" if x is None else format(x, fmt)


for scene in dict.fromkeys(r["scene"] for r in rows):
    sr = [r for r in rows if r["scene"] == scene]
    youngs = sorted({r["young"] for r in sr})
    print(f"\n### {scene}{' [' + variant + ']' if variant else ''}  "
          f"(bodies={sr[0].get('bodies')}, verts={sr[0].get('verts')}, tris={sr[0].get('surface_tris')})")
    print("| iters | " + " | ".join(f"E={y:.0e}" for y in youngs) + " |")
    print("|---|" + "---|" * len(youngs))
    for it in sorted({r["iterations"] for r in sr}):
        cells = []
        for y in youngs:
            r = next((r for r in sr if r["iterations"] == it and r["young"] == y), None)
            if r is None:
                cells.append("")
                continue
            c = f"{ABBR.get(r['failure_mode'], r['failure_mode'])} · {f(r.get('ms_per_step'), '.2f')}ms"
            c += f" · orth {f(r.get('rigidity_orth_max'), '.3f')} · E× {f(r.get('energy_ratio_max'), '.2f')}"
            c += f" · isect {r.get('intersections_max', '-')} · creep {f(r.get('creep_mps'), '.3f')}"
            if r.get("stack_drift_m") is not None and scene != "cube":
                c += f" · drift {f(r['stack_drift_m'], '.3f')} · sink {f(r.get('top_sink_mm'), '.0f')}mm"
            c += f" · gnd {f(r.get('ground_penetration_mm_max'), '.0f')}mm"
            cells.append(c)
        print(f"| {it} | " + " | ".join(cells) + " |")
