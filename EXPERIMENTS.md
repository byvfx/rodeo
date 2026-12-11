# EXPERIMENTS

Append-only lab log. Each entry: date, what was run (config + script), key numbers, conclusion.
Hardware for everything below unless stated: **NVIDIA RTX 4000 Ada Generation Laptop GPU, 12 GB**
(the handoff assumed an 8 GB RTX A4000; the real card has 50% more VRAM), WSL2 Ubuntu 24.04,
driver 596.72. NeDO submodule @ `50b39c7` (2026-12-10). Env: Python 3.14.8, torch 2.14.1+cu126,
warp-lang 1.18.0 from `environment.yml`, plus `gcc/gxx` from conda-forge (Triton needs a C compiler,
not in `environment.yml`), `pyvista`, `imageio-ffmpeg`, `tetgen` 0.8.4, `pytest`.
Checkpoint: `checkpoints/2026-12-05.pt` (the repo also ships `2026-12-08.pt`, untested so far).

---

## 2026-12-10 · Phase 0.1 · NeDO examples, unchanged

- Script: `tools/wsl/run_examples.sh squishy-ball beam-stiffness-ratio sphere`, stats via
  `experiments/phase0_examples_stats.py`. Output: `results/2026-12-10_phase0_examples/`
  (rollout.npz, metrics.jsonl, rollout.mp4 per case).
- ms/step excludes the first metrics window (JIT + CUDA-graph capture). Effective FPS = 60 Hz frames per
  wall second.

| case | verts | surface tris | dt | iters | ms/step | eff. FPS @60 Hz |
|---|---:|---:|---|---:|---:|---:|
| squishy-ball (tet, E=1e5) | 76,309 | 140,828 | 1/300 | 15 | 22.3 | 9.0 |
| beam-stiffness-ratio (tet, 100:1) | 153 | 272 | 1/120 | 15 | 1.28 | 391 |
| sphere (5 cloth layers) | 13,005 | 25,000 | 1/300 | 15 | 5.11 | 39.2 |

- All three complete without failure. Conclusion: env works on this GPU; NeDO runs volumetric scenes
  unchanged. First run of a new scene pays ~3–8 s of Warp/Triton compilation (cached afterwards).

## 2026-12-10 · Phase 0.2 · How NeDO defines a scene (read from code)

- **Plan YAML** (`examples/configs/*.yaml`): `base_config` (→ `config.yaml`), then overrides for
  `material`, `physics`, `solver`, `save_stride`, `check_stride`, and either `sequence:` (cloth/body
  npz dir) or `scene: {type: ...}` dispatched by `examples/scenes.py::generated_scene`.
- **Tet body**: `Scene.procedural(rest=(V,3), positions, velocity, components=(V,), tets=(T,4), ...)`.
  `infer.py` switches to `TetModelBuilder` whenever `scene.tets` is set. Rest = world-space
  positions; tets must have positive signed volume; every vertex must be in a tet. Several bodies =
  one concatenated tet mesh; `components` / `tet_components` only matter for coloring.
  Body–body contact is NeDO's surface self-contact (`SurfaceDetector` on the boundary triangles that
  `TetModelBuilder` extracts) + DAT, exactly like cloth self-contact. The network graph is the tet edges.
- **Static ground / colliders**: kinematic "body" triangles: `body_faces` + `body_at(t) -> (Vb,3)`.
  Contact against it uses `BodyContactQuery` (closest-point planes per vertex), params
  `physics.body_contact_radius / body_contact_stiffness`, friction `material.friction`.
- **Stiffness**: `material.young_modulus`, `poisson_ratio`, `lame_shift` (`TetMaterial`), energy is
  Stable Neo-Hookean (`nedo/energy/tet.py`). Per-tet overrides: `tet_stiffness_scale`, `tet_density`.
- **Contact model** (matters for rigid stacks): per-vertex penalty `k·pen²/r` (`energy/contact.py`),
  *not* mass-scaled. With the example values (k = 1000, r = 2 mm) the equilibrium penetration per vertex
  is `sqrt(F·r/k)`: ~1 mm for a 1 kg box on 16 contact vertices, ~5 mm under a 20-box stack.
- **DAT step cap**: `Solver.max_log_scale = log(0.5·dat_gamma·query_radius)`, so with
  query_radius 5 mm the network can move a vertex at most ~2.1 mm per iteration.
- Our wrapper: `rbdnedo/solvers/nedo_tet.py` reuses `infer.run_rollout` verbatim by swapping in a scene
  generator for `scene.type: rbd_tet_probe` (monkeypatch; submodule untouched).
- §11 open question "fixed topology?": NeDO's `Solver` builds the graph, contact filters and DAT once
  per `Model`; contacts are re-detected per step / on DAT refresh, but vertex and triangle buffers are
  fixed per scene. For §3.2 we would rebuild world-space vertices `x = p + A·x̄` into the *same* buffer
  each iteration (same topology), which fits. To be confirmed in Phase 1.

## 2026-12-10 · §11 · Newton status (from GitHub, not run)

- `SolverNeDO` has **not landed**: newton-physics/newton-neural PR #8 is an open draft (opened 2026-12-08).
  It already has **experimental rigid bodies**: one node per body, 6-D features (force + torque in the
  body frame, separately RMS-normalized), edges = joints only, per-world or per-articulation step scales
  (one length + one angle), a separate checkpoint `nedo_rigid.pt` (width 192) trained on 1–20 ms steps.
  It subclasses `SolverVBD`, so contact comes from VBD. This is the 6-DOF route §10 rejected; it is a
  ready-made comparison point for Phase 2. The only rigid benchmark is a 6-body chain (0.93 ms/step, L40).
- Newton ships `SolverVBD` with rigid-body support (README). No `SolverAVBD` or ABD solver class in Newton
  itself (Style3D's solver mentions affine bodies). An AVBD baseline will have to be built or adapted
  from `SolverVBD` in Phase 1.
