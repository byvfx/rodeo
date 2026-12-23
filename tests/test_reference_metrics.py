"""The per-rollout metrics of the benchmark loop (`experiments/phase1_reference.py`)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.scenes.primitives import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from phase1_reference import rollout_metrics  # noqa: E402


def test_effective_fps_is_60_hz_frames_per_wall_second():
    bodies, q0 = AffineBodies.from_meshes([box((0.1, 0.1, 0.1))], 1000.0, device="cuda", dtype=torch.float64)
    out = SimpleNamespace(q=torch.stack([q0] * 3), status="complete", seconds=[0.5, 0.5], iterations=[1, 1],
                          final_residual=[0.0, 0.0], unconverged=[1])
    m = rollout_metrics(bodies, out, 1 / 120, {}, SimpleNamespace(force_scale=1.0))
    # two steps of 1/120 s to a 60 Hz frame, half a second each: one frame per second
    assert m["ms_per_step_mean"] == pytest.approx(500.0)
    assert m["effective_fps"] == pytest.approx(1.0)
    assert m["steps_not_converged"] == 1
