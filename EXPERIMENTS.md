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

## 2026-12-10 · Phase 0.3 · Stiff-tet rigid probe (NeDO unchanged, checkpoint 2026-12-05)

- Config `configs/phase0_tet_probe.yaml`, script `experiments/phase0_tet_probe.py` (driver
  `tools/wsl/phase0_probe.sh`), output `results/2026-12-10_phase0_tet_probe/` (per-case `metrics.json`,
  `summary.csv/json`, `table_*.md`, mp4s for 4 cases). 112 runs, dt = 1/300, 60 Hz saved frames.
- Scenes: 0.1 m boxes (Kuhn 3×3×3 cells, 64 verts / 162 tets each, no tool needed); 50 Voronoi chunks of a
  0.4 m cube tetrahedralized with **TetGen** (`pip install tetgen` 0.8.4; ~40 tets per chunk, 3,817 verts
  total). Density 1000, ν = 0.3, friction 0.6, contact/DAT settings copied from NeDO's `squishy-ball`.
  Grid: E ∈ {1e5…1e9} × iterations ∈ {5, 10, 20, 30}. Side runs: `stack5y/stack20y` (each box yawed
  U(±3°)), `qr20` (query radius 20 mm instead of 5 mm), `k1e4` (10× contact stiffness).
- Metrics (`rbdnedo/metrics.py`): rigidity = max_b ‖AᵀA − I‖_F of the best-fit affine map per chunk;
  intersections = triangle pairs between different bodies (Warp BVH + `intersect_tri_tri`, unit-tested,
  0 at frame 0 in every run); energy ratio = max_t E(t)/E(0), E = gravity + kinetic; creep = mean
  centroid speed over the last 2 s. Labels (first failing check wins): collapse (top box sank > half a box)
  → explosion → energy_gain (> 1.05) → deformed → intersecting → creeping (> 1 cm/s) → drifting (> 1 cm).

| scene | settings | runs | ok | creeping | drifting | intersecting | deformed | energy gain | collapse | explosion |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cube | base | 20 | 0 | 14 | 0 | 0 | 0 | 6 | 0 | 0 |
| stack5 | base | 20 | 0 | 0 | 1 | 11 | 0 | 2 | 6 | 0 |
| stack20 | base | 20 | 0 | 0 | 0 | 2 | 2 | 0 | 16 | 0 |
| pile50 | base | 20 | 0 | 0 | 0 | 17 | 0 | 0 | 0 | 3 |
| stack5y / stack20y | base, yaw ±3° | 4 / 4 | 0 / 0 | – | – | 4 / 1 | – | – | 0 / 3 | – |
| cube / stack5 / stack20 | qr20 | 4 each | 0 / 0 / 0 | 3 / – / – | – | – / 4 / 2 | – | 1 / – / – | – / – / 2 | – |
| cube / stack5 / stack20 | k1e4 | 4 each | 0 / **1** / 0 | 4 / – / – | – | – | – | – | – / 3 / 4 | – |

Key numbers (base settings unless noted; ms/step excludes JIT; effective FPS ≈ 200 / ms-per-step):
- **Speed**: cube 0.6–2.3 ms/step, 5-stack 0.5–2.8, 20-stack 0.6–5.7, pile 0.9–4.1 (5→30 iterations),
  i.e. 20-stack at 30 iterations ≈ 3–6 ms ≈ 35–70 effective FPS. At these sizes it is launch-bound.
- **Rigidity**: orth drift 0.23–0.25 at E=1e5, ~0.04 at 1e6, 0.004–0.02 at 1e7, 0.002–0.01 at ≥1e8.
- **Single cube never comes to rest in 3 s** (creep 0.01–1.8 m/s). On impact it sinks 7–102 mm into the
  ground (penalty contact, no DAT against colliders; worse with E) and at E ≥ 1e8 it *gains* energy:
  ×1.3–7.7 at 5–10 iterations, still ×3–3.8 at E=1e9 with 20–30 iterations (rebounds above drop height).
- **5-stack**: stands for E ∈ {1e6…1e8} (drift 1–6 cm, creep ≤ 4 cm/s) but bodies interpenetrate:
  7–432 intersecting pairs, 2–4 mm overlaps. The only fully clean run of all 112 is
  `stack5_E1e7_it30_k1e4` (drift 7 mm, creep 1 mm/s, 0 intersections, 2.2 ms/step).
- **20-stack**: never holds cleanly. Collapses at E ∈ {1e5, 1e6} (bends like a soft column) and at most
  1e9 settings; stays up only at E=1e7 it10, E=1e8 it10/20 and the qr20/yaw variants at 1e8 it30
  (sink 15–50 mm, drift 1–12 cm) with 1,200–2,100 intersecting pairs and 2–22 mm overlaps.
- **Pile**: settles at ≥ 10 iterations but 42–241 intersecting pairs in every run; real blow-ups at 5
  iterations (E = 1e5/1e7/1e8: energy ×12–49, chunk distortion > 10⁴). Stiff chunks (≥ 1e8) keep sliding
  (creep 0.3–0.6 m/s).
- No NaNs, no crashes; collision buffers never overflowed (0 dropped vt/ee candidates), so the
  interpenetration is not a capacity problem. Perfect alignment is not the cause either: yawed stacks
  intersect just as much.
- Corrections during the run: the first pile sweep used a 3 m ground and chunks slid off its edge (moved to
  `superseded_pile_ground3m/`, re-run on 40 m); toppled 20-stacks also fall off the 3 m ground and were
  first mislabelled "explosion", now "collapse".

## 2026-12-10 · Phase 0.4 · Answers

- **How stiff before diverging?** It never NaNs; it fails by under-convergence. Above E ≈ 1e7 the
  learned steps cannot resolve impacts: deep ground penetration, energy gain and endless bouncing at
  E ≥ 1e8 even with 30 iterations. E = 1e7 is the practical ceiling, still ~0.4–2% affine strain.
- **Does the 20-stack hold?** No. 0 of 32 runs hold with zero intersections; the best ones stay standing
  but sink 15–50 mm with > 1,000 intersecting triangle pairs.
- **Is "tets as rigid" viable as-is?** No (as expected). It is wobbly at E ≤ 1e6, bouncy and energy-gaining
  at E ≥ 1e8, and inter-body intersections appear in essentially every multi-body run even with DAT on.
  This is the baseline to beat.
- **Implications for Phase 1**:
  (1) *Interpenetration with DAT on* is the most important surprise: §3.3 assumes NeDO's DAT keeps bodies
  apart. Before building body-level truncation on it, find out why it leaks here (suspects: the
  `rest_exclusion_radius` / `filter_rings` filtering, penalty contact pushing through between DAT
  refreshes with `reuse_contacts`, or surface-only tet contact).
  (2) Ground/collider contact is penalty-only, with no truncation, so impacts sink in. The ABD path needs
  colliders inside DAT, or a hard plane.
  (3) The DAT step cap (0.5·γ·query_radius per iteration) limits how fast heavy bodies can be stopped. Raising
  the query radius (qr20) did not fix stacks. 10× contact stiffness gave the only clean 5-stack but
  collapsed every 20-stack.
  (4) Per-iteration residual was not measured (NeDO runs inside a CUDA graph). Phase 1 needs its own loop
  with a residual hook.

## 2026-12-11 · Phase 1.0 · Correction: DAT does not leak; "intersections" were zero-gap contact

- Scripts: `experiments/phase1_dat_leak.py` (driver `tools/wsl/dat_leak.sh`, output
  `results/2026-12-11_phase1_dat_leak/runs.jsonl`), `experiments/phase1_tritri_check.py`,
  `experiments/phase1_penetration_audit.py` (writes `penetration_mm_*` into every Phase 0 metrics.json,
  listing in `results/2026-12-10_phase0_tet_probe/penetration_audit.txt`).
- New metric `rbdnedo.metrics.penetration_depths`: depth of each surface vertex inside another body's closed
  surface (Warp winding-number sign + closest point), unit-tested (10 mm overlap → 10.000 mm, separated → 0).
- Tri-tri counter check on two Kuhn cubes: gaps of +1 mm down to +1 µm give **0** pairs (no false positives),
  but an exact 0 gap gives 150–344 pairs. Depth reads 0 at gap 0 and 0.1 / 1.0 mm for 0.1 / 1 mm overlaps.
- Stepping stack5 (E=1e7, 20 iters) for 900 steps under six settings (graph on/off, reuse_contacts off,
  rest exclusion 0, body–body contact stiffness 0, DAT off) and stack20: the tri-tri count is non-zero
  from step 11–517 onward, but **real penetration stays 0.000 mm in every run**. The contact pairs were
  all present in DAT's snapshot (720 cross-body vt pairs), and each step moved vertices ≤ 0.06 mm.
- Audit of all 112 Phase 0 rollouts (every 10th frame): **0.000 mm penetration in 109 runs.** Only the 3 pile
  blow-ups at 5 iterations have real overlap (inverted elements, metres "deep").
- **Conclusion:** DAT works. Phase 0's "intersecting" label was surfaces pressed to *exactly zero gap*. NeDO's
  penalty `k·pen²/r` is only active inside r = 2 mm and is too weak for the load (a 20-box stack needs
  ~5 mm), so the contact layer collapses and DAT alone holds the surfaces touching. The only clean run
  (stack5, k = 1e4) is the one where contact is stiff enough to keep a positive gap. Phase 0 labels are now
  split into `touching` (pairs > 0, depth 0) and `intersecting` (depth > 1 µm): 41 touching, 0 intersecting
  outside the 3 explosions. The other Phase 0 conclusions (soft/bouncy/energy-gaining, 20-stack does not
  hold) are unchanged.
- Implications for Phase 1: (1) the ABD contact must keep a positive clearance under load: scale the
  penalty with the supported weight, or use a barrier that diverges at zero gap (IPC-style, as the ABD
  paper does) instead of a finite penalty; (2) DAT/body-level truncation can be trusted as the
  non-penetration guarantee; (3) the §5 metric "intersecting triangle pairs" counts zero-gap contact
  as intersection. Report penetration depth alongside it. Whether to change the metric's definition is the
  owner's call (HANDOFF §9: ask before changing metrics).

## 2026-12-11 · Phase 1.1–1.3 · ABD core, contact bridge, reference solvers

- Code: `rbdnedo/abd/` (rest moments by signed tets, M = M4 ⊗ I₃, inertia/gravity/orthogonality with
  analytic gradients and Hessians), `rbdnedo/contact/` (`nedo_bridge.py`, `pair_geometry.py`,
  `truncation.py`), `rbdnedo/solvers/` (`problem.py`, `newton.py`, `block_descent.py`, `simulate.py`).
  Tests: `tests/test_abd_core.py`, `tests/test_contact_bridge.py` (27 tests total, all pass; unit cube mass
  and inertia analytic, FD gradient/Hessian checks for every energy). Diagnostic:
  `experiments/phase1_stall_debug.py`; smoke runs: `experiments/phase1_smoke.py`.
- Design: body math in batched torch float64 (deviation from "prefer Warp": 12 DOF per body is tiny;
  per-vertex contact detection and DAT still run in NeDO's Warp kernels). NeDO supplies detection and DAT;
  a zero-mass, zero-stiffness NeDO surface model with same-body pair filters gives contact-only terms.
  HANDOFF §11 question answered: the collision code accepts world vertices rebuilt from (p, A) each
  iteration with fixed topology, unchanged.
- **Three properties of NeDO's contact energy stop a second-order solver, each found by measurement:**
  1. *float32.* Gaps of ~0.1 mm from float32 world positions. Re-evaluated value/gradient/Hessian in float64
     torch with the same formulas (agrees with NeDO's own `Energy` to float32 accuracy, tested).
  2. *Friction is not a potential.* NeDO's friction force uses the current load, normal and contact point
     but its gradient holds the load fixed. On a resting 5-stack even Newton with an exact
     finite-difference Jacobian 2-cycles at ‖∇E‖ ≈ 3.5e-2 (frictionless: 1e-10). Fix: IPC-style lagging,
     μ·load, normal and contact point frozen at the step start (`AbdParams.lagged_friction`, default on).
     Cost: no friction in the first step of a new contact.
  3. *Parallel edge–edge pairs.* Their distance has a V-shaped kink under relative rotation, and in an
     aligned stack every edge pair is parallel: the FD Jacobian is asymmetric (6e5 in the rotation block)
     and Newton stalls at 7e-2. Fix: IPC's edge–edge mollifier (`ContactParams.ee_mollifier = 1e-3`).
  With 2 and 3 the energy is a C1 potential and plain Newton reaches 1e-9 to 1e-10 on stack5/stack20.
  Both switches off reproduces NeDO's field. Owner approved keeping both (2026-12-11).
- Block descent is VBD-style (coloured per-body 12×12 Gauss–Seidel on the same penalty energy), **not** full
  AVBD: no augmented-Lagrangian dual update, so every solver minimizes the same objective.
- Contact stiffness k = 1e5 (NeDO example value 1e3 cannot carry a stack, see Phase 1.0); stacks/walls start
  with 2.5 mm gaps, outside the 2 mm contact radius (a 1 mm start gap pre-loads each contact with ~50 N per
  vertex and stalled the first step). Stopping rule: ‖∇E‖ ≤ tol · max(‖∇E(q₀)‖, g‖m‖₂).
- Smoke (RTX 4000 Ada, dt 1/120, 240 steps, Newton): stack20 (7680 tris) 3.3 iters/step; wall of 39 bricks
  (15936 tris) 3.2; pile50 (18874 tris) 11.5 mean, capped at 30 during impact. Penetration 0.000 mm everywhere.

## 2026-12-11 · Phase 1.4–1.6 · Reference benchmark, export, zero-shot pseudo-node NeDO
- `experiments/phase1_reference.py` + `configs/phase1_reference.yaml` → `results/2026-12-11_phase1_reference/`
  (`summary.md`, per scene `metrics.json`, `residual.png`, `<solver>.mp4/.npz`). RTX 4000 Ada Laptop 12 GB,
  dt 1/120, 240 steps, k = 1e5, μ = 0.6, κ = 1e8, seeds in config. 7 scenes (1–50 bodies, 384–18874 tris)
  × 5 solvers; all 35 rollouts complete, max penetration 0.000 mm, orth error ≤ 5.5e-3.
- Projected Newton (rel_tol 1e-6): 0.2–4.2 iters/step on drop/stacks/wall (17–255 ms/step), 12–15 on the
  two 50-body rubble scenes (405–478 ms). Residual traces reach 1e-10–1e-11 in 5–8 iterations at rest.
- Block descent (VBD-style, 50-iteration cap): converges on drop/stack5 and the rubble scenes (29 iters) but
  hits the cap every step on stack20/stack20y/wall (median rel. residual 8.5e-3 / 7.3e-4 / 1.6e-4,
  1.6–3.0 s/step): information travels one body per sweep. This is the baseline's weak spot for Phase 2.
- Zero-shot pseudo-node NeDO (pretrained cloth weights, 30 iterations, body-level truncation): never
  converges. Median rel. residual after 30 iterations: frame points ~1.0 (no progress), raw q rows
  2e-3–2e-1, balanced frame points 9e-3–1e-1. First iterations *raise* the residual by 2–3 decades
  (orthogonality stiffness κ is far outside the cloth training distribution), then it decays slowly.
  Rollouts stay intersection-free only because of the truncation; rubble still moving at 2 s
  (creep up to 1.1 m/s). Expected; it is the Phase 2 motivation, not a usable solver.
- Caveats: NeDO timings use the plain PyTorch network (no fused/CUDA-graph path) and all solvers carry
  Python overhead, so ms/step is indicative only; iterations are the fair axis for now. Dense (12B)²
  Cholesky in Newton will not scale past a few hundred bodies. `tools/houdini/` scripts are unit-tested
  for the transform convention but not yet run inside Houdini (Phase 1 exit item still open).
  `.gitignore` fixed: `results/*/` had been hiding metrics/plots from git since Phase 0.

## 2026-12-11 · Project renamed to RODEO
- RODEO = Rigid-body Optimizer for Destruction, Extending NeDO. Python package `rbdnedo` → `rodeo`,
  distribution name `rbd-rodeo`, Houdini scripts `tools/houdini/rodeo_*.py`. Entries above keep the old names.
- `tools/wsl/*.sh` now locate the repo from their own path, so the checkout folder can be renamed freely.
  No behaviour change: 27 tests pass, stack5 smoke identical.
