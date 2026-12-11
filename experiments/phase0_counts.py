"""Failure-mode counts per scene/variant from summary.json (Phase 0.3)."""
import collections
import json
import sys
from pathlib import Path

rows = json.loads((Path(sys.argv[1]) / "summary.json").read_text())
groups = collections.defaultdict(collections.Counter)
for r in rows:
    groups[(r["scene"], r.get("variant", ""))][r["failure_mode"]] += 1
modes = ["ok", "creeping", "drifting", "touching", "intersecting", "deformed", "energy_gain", "collapse", "explosion", "nan"]
print("| scene | variant | runs | " + " | ".join(modes) + " |")
print("|---|---|---:|" + "---:|" * len(modes))
for (scene, variant), c in groups.items():
    print(f"| {scene} | {variant or 'base'} | {sum(c.values())} | " + " | ".join(str(c.get(m, 0)) for m in modes) + " |")
