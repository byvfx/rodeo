"""Run NeDO *unchanged* on a `TetScene` (Phase 0.3 stiff-tet rigid probe).

Reuses `third_party/nedo/infer.py::run_rollout` as-is: we only swap its scene generator for one
that understands our `TetScene` plans (monkeypatch at import time, no edits to the submodule).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
NEDO = REPO / "third_party" / "nedo"


def _import_nedo():
    if str(NEDO) not in sys.path:
        sys.path.insert(0, str(NEDO))
    import infer  # noqa: E402  (NeDO's own inference script)
    return infer


def _make_generator(original):
    import torch
    import trimesh
    from nedo.scene import Scene

    from rbdnedo.scenes.tet_probe import build

    def generated_scene(plan, directory, dt, device):
        spec = plan["scene"]
        if spec.get("type") != "rbd_tet_probe":
            return original(plan, directory, dt, device)
        ts = build(spec["params"])
        g = trimesh.creation.box(extents=[spec["ground_side"], spec["ground_thickness"], spec["ground_side"]])
        g.apply_translation([0, -spec["ground_thickness"] / 2, 0])
        ground_v = torch.as_tensor(np.asarray(g.vertices), dtype=torch.float32, device=device)
        ground_f = torch.as_tensor(np.asarray(g.faces), dtype=torch.long, device=device)
        rest = torch.as_tensor(ts.rest, dtype=torch.float32, device=device)
        return Scene.procedural(
            rest=rest,
            positions=rest.clone(),
            velocity=torch.zeros_like(rest),
            components=ts.vertex_body.astype(np.int64),
            body_faces=ground_f,
            times=np.array([0.0, spec["duration"]]),
            body_at=lambda _t: ground_v,
            device=device,
            tets=torch.as_tensor(ts.tets, dtype=torch.long, device=device),
            tet_components=ts.tet_body.astype(np.int64),
        )

    return generated_scene


def write_plan(path: Path, *, scene_params: dict, young: float, iterations: int, duration: float,
               dt: float, base: dict, render: dict | None = None) -> dict:
    """Write a NeDO plan YAML (same schema as examples/configs/*.yaml)."""
    plan = {
        "base_config": str(NEDO / "config.yaml"),
        "material": {**base["material"], "young_modulus": float(young)},
        "physics": {**base["physics"], "dt": float(dt)},
        "solver": {**base["solver"], "iterations": int(iterations)},
        "save_stride": int(base["save_stride"]),
        "check_stride": int(base["check_stride"]),
        "scene": {
            "type": "rbd_tet_probe",
            "params": scene_params,
            "duration": float(duration),
            "ground_side": float(base["ground_side"]),
            "ground_thickness": float(base["ground_thickness"]),
        },
    }
    if render:
        plan["render"] = render
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(plan, sort_keys=False))
    return plan


def run(plan_path: Path, weights: Path, out: Path):
    infer = _import_nedo()
    infer.generated_scene = _make_generator(infer.generated_scene)
    infer.run_rollout(plan_path, weights, out)


def timing_from_metrics(out: Path) -> dict:
    """ms/step from NeDO's metrics.jsonl, excluding the first check window (JIT + graph capture)."""
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) < 2:
        return {"ms_per_step": float("nan"), "timing_rows": len(rows)}
    a, b = rows[0], rows[-1]
    steps = b["step"] - a["step"]
    return {
        "ms_per_step": 1000.0 * (b["seconds"] - a["seconds"]) / max(steps, 1),
        "timing_rows": len(rows),
        "body_max_depth_mm_last": b.get("body_max_depth_mm"),
        "body_max_depth_mm_max": max(r.get("body_max_depth_mm", 0.0) for r in rows),
        "vt_dropped_max": max(r.get("vt_dropped_last_query", 0) for r in rows),
        "ee_dropped_max": max(r.get("ee_dropped_last_query", 0) for r in rows),
    }
