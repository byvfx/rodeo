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

## 2026-12-11 · Prior-art search, and a correction to the 2026-12-10 Newton entry
- Web search plus a read of newton-physics/newton-neural PR #8 at `6491141` (draft, "Add SolverNeDO"). Not a
  citation crawl; the NeDO paper is days old.
- **Correction:** the §11 entry says the only rigid benchmark is a 6-body chain. That is the only rigid *timing*
  row. The PR also ships `example_nedo_box_stack.py`: five free boxes with body-body friction contact, dt 1/240,
  passing if the order is kept and nothing moves faster than 0.1 m/s after 3 s.
- Read from the PR source: one node per body, edges = non-free joints only, so **free bodies in contact share no
  edge** (the network acts per body; gradient RMS per free body; one pair of step scales per world by default).
  Body-body contact is Newton's quadratic penalty at the shape margins: no multipliers, and truncation (DAT)
  only for body-cloth, so no penetration guarantee between bodies.
- Adjacent work: FNOpt (learned optimizer, cloth only); FIGNet / SDF-Sim / RigidFormer (learned simulators, no
  objective or guarantee); M-ABD, Projective ABD, Distributed ABD (classical); DeepFracture (fracture patterns).
  No learned ABD solver, no learned optimizer evaluated on stacks or rubble, none with glue fracture.
- Conclusion: "NeDO for rigid bodies" belongs to the NeDO authors. What is open is contact-rich rigid scenes
  (deep stacks, rubble, fracture) with convergence measured. Next entry tests their checkpoint on our scenes.

## 2026-12-11 · Phase 1 side experiment · the NeDO authors' rigid checkpoint on the benchmark scenes
- Config `configs/phase1_nedo_rigid.yaml`, script `experiments/phase1_nedo_rigid.py`, run with
  `tools/wsl/nn_py.sh` in a separate env (`tools/wsl/setup_newton_neural.sh`: newton-neural PR #8 @ `6491141`,
  newton 1.8.0, warp 1.19.0, torch 2.15.0+cu132, Python 3.12). Output
  `results/2026-12-11_phase1_nedo_rigid/` (`summary.md`, per scene `metrics.json`, `residual.png`, npz, mp4).
  RTX 4000 Ada Laptop 12 GB. Seed 0.
- Scenes: the seven Phase 1 scenes as Newton shapes (boxes as box primitives, rubble as convex hulls; 1–50
  bodies, 384–18874 tris in our meshes) plus the PR's own 5-box stack (`nn_stack5`, dt 1/240, 3 s). dt 1/120,
  240 steps, 10/20/30 iterations (60 on the 20-stack), contact material of the PR's examples (ke 3e4, kd 0,
  μ 0.6, margin 2.5 mm). Rest scenes start 5.5 mm apart, just outside the 5 mm contact band.
- Residual = ‖force, torque / 0.1 m‖ of the step objective at the final iterate over g‖m‖₂, read by a probe
  subclass of `SolverNeDO`. Timing = the stock solver replayed from a CUDA graph, as the PR's examples step.
  Penetration = our `penetration_depths` on the world meshes.

NeDORigid with the packaged default (`scale_by="world"`); residual is the median over the last 0.5 s:

| scene | bodies | iters | outcome after 2 s | residual | creep max m/s | pen mm | ms/step |
|---|---:|---|---|---|---|---|---|
| stack5 | 5 | 10 / 20 / 30 | holds | 1.5e-3 / 4.2e-4 / 4.0e-4 | 0.0023 / 0.0005 / 0.0002 | 0 | 1.0 / 1.8 / 3.3 |
| nn_stack5 (dt 1/240) | 5 | 10 / 20 / 30 | holds | 1.8e-1 / 3.4e-2 / 8.5e-3 | 0.013 / 0.010 / 0.010 | 0 | 1.2 / 1.8 / 2.9 |
| wall | 39 | 10 / 20 / 30 | holds | 1.6e-3 / 1.3e-3 / 1.5e-3 | 0.0011 / 0.0011 / 0.0005 | 0 | 1.0 / 2.0 / 3.2 |
| stack20 | 20 | 10 | thrown apart | 7.3e-2 | 3.6 | 15.4 | 0.95 |
| stack20 | 20 | 20 / 30 / 60 | upright, top drifts 127 / 67 / 44 mm | 1.4 / 0.72 / 0.30 | 0.27 / 0.24 / 0.17 | 0 | 1.9 / 2.7 / 6.1 |
| stack20, dt 1/300 | 20 | 10 / 20 | falls | 0.49 / 2.3 | 5.0 / 2.4 | 0 | 1.4 / 1.8 |
| stack20, dt 1/300 | 20 | 30 / 60 | upright, top drifts 40 / 16 mm | 0.75 / 4.9e-3 | 0.19 / 0.10 | 0 | 2.7 / 5.3 |
| stack20y | 20 | 10 / 20 / 30 | falls / leans 11° / drifts 10 mm | 3.9e-2 / 0.58 / 0.79 | 1.6 / 0.52 / 0.17 | 15.1 / 0 / 0 | 1.3 / 2.0 / 3.0 |
| pile50 | 50 | 10 / 20 / 30 | settles into a single layer | 2.8e-2 / 1.8e-3 / 6.4e-4 | 0.68 / 0.33 / 0.36 | 0.8 / 21.3 / 2.4 | 1.3 / 2.3 / 3.2 |
| hulls50 | 50 | 10 / 20 / 30 | settles into a single layer | 5.2e-2 / 1.3e-2 / 1.6e-2 | 0.24 / 0.22 / 0.11 | 0 / 2.2 / 9.8 | 1.3 / 2.2 / 3.1 |

- **Shallow structures are fine.** The 5-stacks and the 6-row wall hold with zero penetration and mm/s creep at
  10 iterations. The PR's own scene passes its own test (< 0.1 m/s) but still creeps at 1 cm/s.
- **The 20-stack never comes to rest.** It is thrown apart at 10 iterations and at 20–60 iterations it stays
  upright while the top slides 16–127 mm in 2 s at 0.1–0.27 m/s. The 25–29 mm top drop is the penalty
  equilibrium, not sinking. At dt 1/120 the residual is still 0.3 of the total weight after 60 iterations.
  This fails our Phase 2 gate (20-stack at rest in ≤ 20 iterations) at every setting tried.
- **Rubble interpenetrates.** Residuals fall to 1e-3–1e-2 at 30 iterations, but pieces overlap by 2–21 mm and
  the fastest still moves 0.1–0.4 m/s (mean ≤ 5 mm/s): penalty contact with no truncation between bodies.
- **Per-body step scales** (`scale_by="articulation"`) are worse: the 20-stack collapses at every iteration
  count and hulls50 explodes (creep 28–142 m/s, one run leaves the scene). On the yawed scenes it first trips
  the package's tf32-vs-fp32 consistency check; with `precision: fp32` it runs, and stack20y still collapses.
- Repeatability: not bit-reproducible. Settled scenes repeat (stack5 residual 4.2e-4 vs 4.0e-4, wall 1.6e-3
  twice); unsettled ones do not (stack20 at 30 iterations: top drift 67 vs 149 mm; pile50 penetration 2.4 vs
  16.9 mm). The probe changes a stack5 rollout by 3e-3 over 120 steps, inside that spread.
- **No block-descent verdict from this run.** `SolverVBD(rigid_compliant_alm=False)`, the plain-penalty block
  solve on NeDO's own objective (deprecated in Newton), throws a resting 5-stack apart in the first step,
  unmodified. Stock AVBD at these scene settings is erratic (stack5 at 30 iterations: 13 and 19 mm overlap in two
  runs) and drops the 20-stack and the wall at dt 1/120; at dt 1/300 the wall holds (2–4 cm/s creep) and the
  20-stack still falls. It was not tuned the way Newton's own VBD examples are (ke 1e4–1e5, caller-run
  collision, 1/300 s steps), so this says nothing about AVBD. It runs at 0.2–1.1 ms/step here.
- Conclusion: the authors' rigid checkpoint does not already solve our target. It handles a few bodies and wide,
  shallow structures, and fails on the deep stack and on penetration in rubble. That matches what a graph
  without contact edges would do (no path for load to travel down a stack), but this run does not isolate the
  cause: the checkpoint is labelled experimental, these scenes are likely outside its training set, and its
  penalty contact differs from ours, so residuals are comparable in trend only (our Newton reference reaches
  1e-7 on stack20 in 3–4 iterations on our own energy). All timings are launch-bound at these sizes.

## 2026-12-11 · Phase 1 side experiment · Tuning Newton's AVBD (`SolverVBD`) as the block-descent baseline
- Config `configs/phase1_avbd_tune.yaml` (stages `diagnose`, `sweep`, `axis`, `final`, and the `minimal` cases),
  scripts `experiments/phase1_avbd_tune.py` (our scenes, through `phase1_nedo_rigid.py`) and
  `experiments/phase1_avbd_minimal_stack.py` (a stack written against Newton only). Output
  `results/2026-12-11_phase1_avbd_tune/<stage>/` (`metrics.json`, `summary.md`, `minimal/drift.png`, npz and mp4
  for `final`). Env as the previous entry (newton 1.8.0, warp 1.19.0), RTX 4000 Ada Laptop 12 GB, seed 0, 2 s per
  run, 1–50 bodies, 60–18874 tris in our meshes (60 is `nn_stack5`, five unsubdivided boxes; Newton itself
  collides box primitives and convex hulls). `phase1_nedo_rigid.py` now passes through any `shape` key, collision
  `pipeline` options, solver `options` and `newton_up`.
- **Why the previous entry's AVBD was erratic:** Newton's builder defaults to a 10 cm contact detection gap. With
  it, two identical runs disagree (stack5, 30 iterations: one stands, one falls 211 mm). At 5 mm the stack5 runs
  repeat to the printed digit. Runs that collapse still differ between repeats at 5 mm (stack20, 10 iterations:
  top drift 429 and 146 mm, with sticky matching 839 and 469 mm; the wall likewise), so the smaller gap settles
  whether a 5-stack stands, not how a collapse plays out. With contact matching `sticky` plus
  `rigid_contact_history` (multipliers kept across steps) the 5-stack stands at 10 and 30 iterations, the boxes
  still twisting 3–6° about the vertical; `latest` matching drops it; a 256-entry contact buffer changes nothing
  on the stacks.
- **Sweep** (5 mm gap, sticky + history): ke 3e4–3e7 × kd 0/100 × dt 1/120, 1/300 × 10/30 iterations on stack20
  and the wall, 64 runs. stack20 collapses in all 32. The wall holds only at ke 3e4, dt 1/300.
- **Not the up axis.** Stage `axis` builds the same scenes z-up: the same collapses. A z-up stack with every box
  at exactly the identity rotation and exactly in line does stay up (drift 0.0 mm, still bouncing at 0.11 m/s),
  which looked like a fix for a while. It is a symmetry artefact: 0.1 mm of offset or a 10° yaw and it falls.
- **Minimal stack** (Newton only, z-up, 10 cm 1 kg boxes offset by up to 0.1 mm, ke 3e4, dt 1/300, 10 iterations
  unless stated): 5 boxes rest (0.4 mm drift, 5 mm/s). 10 creep (6.6 mm, 7.8° twist, 3 cm/s). 15 lean 282 mm.
  20 collapse, also at 30 and 100 iterations, at ke 1e6, with cold contacts, with `latest` matching and on the
  deprecated legacy path with a penalty ramp (beta 1e5, with and without alpha 0.95). At dt 1/600–1/2400 the
  20-stack stays upright but the top slides 12–72 mm at 0.19–0.32 m/s (ke 1e5: 18–41 mm at 0.10–0.14 m/s).
  The whole set was run twice; only the second run is committed (the first stopped on a formatting bug before
  writing its table). Between the two, the 5-, 10- and 15-box cases gave the same numbers, the collapses did not
  (0.1 mm jitter case: 852 then 1108 mm), and the small-step creep repeated only roughly (dt 1/600: 84 then
  72 mm; dt 1/1200: 20 then 12 mm).

Final configuration (5 mm gap, sticky + history, 256-entry buffer, ke 3e4, kd 0, μ 0.6, margin 2.5 mm). Two runs
per cell; a range is given where they differ, and collapses differ in detail between runs:

| scene | bodies | dt 1/120, 10 / 30 iterations | dt 1/300, 10 / 30 iterations | ms/step |
|---|---:|---|---|---|
| stack5 | 5 | holds, creep 8 / 4 mm/s, twist 6° / 3° | holds, creep 18 / 6 mm/s | 0.5–1.5 |
| nn_stack5 | 5 | falls | holds, creep 3.9 / 3.7 cm/s | 0.5–1.5 |
| wall | 39 | collapses | holds, top drift 11.6–11.7 mm, creep 2.5–3.0 cm/s | 0.4–1.0 |
| stack20, stack20y | 20 | collapse | collapse | 0.3–2.0 |
| pile50 | 50 | overlaps 25 mm | overlaps 0.6 / 3.6 mm, fastest piece 0.33 / 0.49 m/s | 0.8–1.2 |
| hulls50 | 50 | overlaps 8 / 18 mm | no overlap, fastest piece 1.3 / 4.2 cm/s | 0.4–1.1 |

- **NeDORigid again with the 5 mm gap** (dt 1/120, 10 / 30 iterations, two runs each), since its runs had used
  the 10 cm default too: same picture as the previous entry, and still not repeatable where it does not settle.
  stack5, nn_stack5 and the wall hold in both runs (creep 0.2–24 mm/s). stack20 is thrown apart at 10
  iterations; at 30 the top slides 48 mm in one run and 185 mm in the other (0.27 and 0.33 m/s), the second
  leaning 7°. stack20y falls, then drifts 88 and 113 mm. pile50 overlaps 2.5–2.9 / 8.9–16.7 mm, hulls50
  0 / 1.6–9.6 mm. The gap did not drive those results.
- Cost per simulated second, all launch-bound at these sizes: AVBD at dt 1/300 and 10 iterations 0.10–0.23 s;
  NeDORigid at dt 1/120, 0.14–0.30 s at 10 iterations and 0.31–0.42 s at 30.
- **Conclusion.** This replaces "says nothing about AVBD" in the previous entry. The fair AVBD baseline in this
  Newton version is a 5 mm gap, sticky matching with history, dt 1/300 and 10 iterations. It is the cheapest
  solver here and handles the 5-stacks, the wall and convex rubble. It does not rest a stack deeper than about
  10 boxes at any setting tried, and neither does NeDORigid. Our projected Newton reference is still the only
  solver that brings the 20-stack to rest, so the Phase 2 gate scene has no fast baseline that passes it.
- Caveats: one Newton version (the one pinned by the newton-neural branch), not the AVBD paper's own code, and
  penalty contact on box primitives. The stack failure reproduces without any of our code, so
  `phase1_avbd_minimal_stack.py` can serve as a report upstream. Residuals were not measured for AVBD.

## 2026-12-11 · Phase 1 exit · Rollouts checked inside Houdini, Blender and Godot
- Tooling, nothing simulated, so no config: `tools/houdini/verify_rollout.py`, `tools/blender/rodeo_import.py`,
  `tools/godot/` (viewer project), `rodeo/io/gltf.py`, batch scripts in `tools/dcc/` (see its README). Output
  `results/2026-12-11_phase1_dcc/` (`metrics.json`, `summary.md`; scenes, glTFs and videos are not tracked).
  Houdini 21.0.671, Blender 5.2.0 LTS, Godot 4.2.2, RTX 4000 Ada Laptop 12 GB. Input: the 35 rollouts of the
  reference benchmark (7 scenes × 5 solvers) and the 48 `final` rollouts of the AVBD entry (8 scenes × tuned AVBD
  and the NeDO authors' checkpoint), all 121 frames at 60 fps, 1–50 bodies, 60–18874 tris. Each application's
  check compares what it shows with the file at 5 frames per rollout (Godot: up to 10).
- **Houdini (the open Phase 1 exit item).** The README network (Python SOP rest geometry → Pack by name →
  Python SOP apply) built from the two loader scripts unchanged, unpacked and compared point by point: largest
  difference 0.59 µm over the 35 reference rollouts (float32 storage; tolerance 100 µm), all polygons facing
  outward. The first run found that the loader had never worked: `rodeo_apply.py` passed a 3×3 matrix to
  `PackedPrim.setTransform`, which Houdini rejects. It now writes the `transform` intrinsic. The unit test of
  the algebra could not have caught that.
- **Blender.** One object per piece, keyed every frame, rotation = nearest rotation of `A` (objects cannot hold
  the affine stretch). 83 rollouts: 0.07 µm against the rotation-only positions; dropping the stretch moves a
  vertex by at most 2.2 µm (reference rollouts; the Newton-engine rollouts are exact rotations).
- **glTF and Godot, two findings.** (1) Blender's glTF exporter drops rotation channels whose quaternion
  components all stay within 1e-4: 11 of the 39 bricks of the resting wall, about 0.01° each. The glTF is now
  written by `rodeo/io/gltf.py` (numpy only, `tests/test_gltf.py`). (2) With every key correct in the track,
  Godot's AnimationPlayer shows rotations up to 0.2° off (matrix entries up to 3.8e-3) for pieces within a
  fraction of a degree of a 90° pitch: 5 of 83 rollouts, all collapsing AVBD stacks or walls. The viewer
  samples the tracks itself and sets quaternions: 83 rollouts, positions equal at float32, rotation-matrix
  entries within 3.7e-7. Godot also resamples glTF animation to 30 fps and drops near-constant tracks unless
  told not to; the viewer turns both off.
- Videos: 35 Houdini (viewport), 83 Blender (EEVEE), 83 Godot, 22 side-by-side (`compare/`: per scene
  Newton | block descent | NeDO zero-shot, Newton | tuned AVBD | NeDO authors' checkpoint, and the Newton
  rollout in Houdini | Blender | Godot; one grid of all
  scenes). The Blender and Godot videos of a scene share the camera fitted to its Newton reference; Houdini
  frames each rollout on itself. 29 unit tests pass.
- **Phase 1 exit criteria, all met:** converged reference sims (Phase 1.4–1.6 entry: 35 rollouts complete,
  Newton median residual ≤ 2.2e-7); residual-vs-time plots for Newton, block descent and pseudo-node NeDO
  (`results/2026-12-11_phase1_reference/<scene>/residual.png`); gradient tests passing; a scene correct in
  Houdini (this entry: all seven, every solver).
- Caveats: the Houdini videos are viewport renders without ground shadows (the `.hip` files are there for
  Karma). The 48 Newton-engine rollouts were not run through Houdini. Unreal was not tried. Still open from
  earlier entries: AVBD's residual in our energy is not measured, and our own block descent is VBD-style
  without the augmented-Lagrangian contact the handoff lists (Newton's AVBD stands in for it as the baseline).

## 2026-12-11 · Phase 2 · Body network, first full training run
- `configs/phase2_body_gnn.yaml`, `experiments/phase2_train.py --run base` (then `--eval --iterations 20,10,30`,
  `--plot`), output `results/2026-12-11_phase2_body_gnn/base/` (`metrics.json`, `training.png`; weights, rollouts
  and 24 videos not tracked). RTX 4000 Ada Laptop 12 GB, seed 0, dt 1/120, κ 1e8, contact as in Phase 1.
  A 3000-iteration `--run smoke` came first (169 s, no bad states; not a usable solver, as expected).
- **What was built** (`rodeo/nn/`, `rodeo/solvers/body_gnn.py`, `rodeo/train/`, `rodeo/scenes/worlds.py`, 15
  new tests, 44 pass). One node per body, edges between bodies with a contact candidate, 199,496 parameters,
  two aggregation steps. Training follows NeDO: the gradient of the step energy at the updated state is the
  upstream gradient, one iteration deep, Muon + AdamW, lr 1e-4 → 1e-7, budgets 10/20/30, horizons up to 128.
- **Where it departs from the handoff's sketch — these are my choices, to be confirmed or changed at the gate:**
  (1) the network only proposes rigid motion (translation + exact rotation) for bodies in contact; the stretch
  part of `A` takes an analytic Newton step; (2) bodies with no contact candidate take an exact 12×12 Newton
  step and never see the network; (3) the body-level trust-ball truncation stays on in training and is treated
  as identity in the backward pass; (4) training scenes are random stacks, walls, piles and drops packed 16 to
  a problem on a 2 m grid, so one gradient call serves the batch. The benchmark scenes are not trained on.
- **Training.** 100,000 iterations, 2 batches × 16 worlds, 4587 s (46 ms per iteration). No non-finite or
  runaway state in any world (0 of 500 log intervals); mean line-search fraction 0.986. Step-end residual
  ‖∇E‖/(g‖m‖), mean over worlds: 114 at the start, about 2 from 20,000 iterations on (median 1.8 over the
  last 10,000). It stops improving there; the checkpoint rollouts keep improving as the learning rate falls
  (stack20 median residual 5.3e-2 → 3.7e-3, top drift 27–142 mm before 50,000 → 9 mm at the end; `training.png`).
- **Benchmark scenes, 240 steps (2 s), fixed 20 iterations per step.** Residual is the median over steps; ms is
  the median per step. Newton and block descent are the Phase 1 reference rollouts of the same scenes.

| scene | bodies | tris | Newton res · ms | block descent res · ms | network res · ms | creep mm/s: network (Newton) | top drift mm: network (Newton) |
|---|---:|---:|---|---|---|---|---|
| stack5 | 5 | 1920 | 1.3e-7 · 17 | 1.0e-6 · 107 | 8.2e-6 · 285 | 0.1 (0.0) | 0.67 (0.00) |
| stack20 | 20 | 7680 | 4.1e-8 · 255 | 8.5e-3 · 2989 | 3.9e-4 · 312 | 12.4 (1.6) | 11.1 (0.61) |
| stack20y | 20 | 7680 | 2.0e-7 · 116 | 7.3e-4 · 1584 | 3.8e-4 · 349 | 17.5 (0.0) | 4.94 (0.00) |
| wall | 39 | 15936 | 2.2e-7 · 143 | 1.6e-4 · 1867 | 4.8e-6 · 328 | 0.2 (0.5) | 2.02 (1.89) |
| pile50 | 50 | 18874 | 8.7e-8 · 478 | 9.5e-7 · 843 | 1.2e-2 · 368 | 80.6 (258.6) | – |
| hulls50 | 50 | 2490 | 8.1e-8 · 405 | 8.2e-7 · 880 | 7.5e-4 · 319 | 3.3 (31.6) | – |
| drop | 1 | 384 | 6.9e-8 · 27 | 6.9e-8 · 81 | 4.3e-7 · 381 | 0.0 (0.0) | 61.8 (49.2) |

- All 21 rollouts (7 scenes × 10/20/30 iterations) complete with zero penetration; orthogonality error at most
  2.3e-3. Nothing collapses: both 20-stacks and the wall stand for the 2 s, which tuned AVBD and the NeDO
  authors' checkpoint did not manage (previous entries). But the 20-stack is not at rest: at 20 iterations
  the top box creeps at 12 mm/s and has slid 11 mm; Newton's has slid 0.6 mm.
- **Iteration budget, stack20:** residual 3.3e-3 / 3.9e-4 / 9.2e-5 at 10 / 20 / 30 iterations, creep
  34 / 12 / 8 mm/s. pile50: 7.9e-2 / 1.2e-2 / 3.9e-3, creep 146 / 81 / 14 mm/s. So the error falls by a factor
  of 0.8–0.9 per iteration: linear convergence, where Newton reaches 1e-7 in at most 15 iterations a step. hulls50 is not
  monotone (one piece moving at 0.36 m/s at the end of the 30-iteration run, 3 mm/s at 20).
- **Cost.** 16–19 ms per iteration whatever the scene (the one-body drop costs as much as the 50-piece pile):
  launch overhead, not arithmetic. With a fixed budget of 20 that is 285–381 ms per step, slower than the
  Newton reference on five of the seven scenes. The evaluation ran the full budget on every step (the solver's tolerance test was not used), so easy steps pay for 20.
- **Against the gate** (20-stack and 500-piece pile at rest in ≤ 20 iterations, no intersections, lower
  residual per ms than block descent): intersections pass. Rest fails on the 20-stack and the 50-piece pile.
  Against block descent the network is ahead on the two 20-stacks and the wall (lower residual in a quarter to a
  tenth of the time) and behind on stack5, both piles and the drop, where block descent converges. The
  500-piece pile has not been run. As trained, this is a no-go for the pure network; the handoff's fallback
  (network warm start + a few block-descent or Newton iterations) is untested.
- Not done yet: the ablations the handoff asks for (aggregation steps 1/2/4, world vs island step scale,
  joint vs split normalization; "pretrained init" has no counterpart, the architecture shares no layer with
  NeDO's), residual-vs-time traces within a step, the 500-piece pile, any tuning of the per-iteration cost.
- Caveats: one seed, one training run. Step-end residual maxima are large in places (wall 3.9e2 at every
  budget, a single step; not investigated). The timing columns for the network were taken while Godot,
  Blender and Houdini rendered on the same GPU for a few minutes of the evaluation, hence medians.
  The trust ball limits any solver here to 4.25 mm of vertex motion per iteration, about 10 m/s at 20
  iterations; none of these scenes reaches it.

## 2026-12-11 · Phase 2 · 500-piece pile: Newton, block descent, body network
- `configs/phase2_pile500.yaml`, `experiments/phase2_pile500.py` (the Phase 1 benchmark loop; the network is
  now a solver kind there), output `results/2026-12-11_phase2_pile500/` (`pile500/metrics.json`,
  `pile500/residual.png`, `summary.md`; rollouts and videos not tracked). RTX 4000 Ada Laptop 12 GB, seed 0,
  dt 1/120, 240 steps (2 s), contact and κ as in Phase 1. Scene: a 0.86 m box in 500 Voronoi cells (pieces
  the size of pile50's), dropped from 8 layers of 8 × 8: 500 bodies, 100,660 vertices, 199,320 triangles.
  Network: `base/weights.pt` of the previous entry, fixed 20 iterations. GPU memory 9.8 GB of 12.3 GB.
- Rollouts. Every one completes with zero penetration.

| solver | s per step | iterations per step | median residual | max residual | fastest piece in the last 0.5 s |
|---|---:|---:|---:|---:|---:|
| projected Newton (≤ 50, tol 1e-6) | 6.81 | 30.7 | 1.6e-6 | 2.9e2 | 0.86 m/s |
| block descent (≤ 50, tol 1e-6) | 2.08 | 45.2 | 1.1e1 | 6.0e1 | 0.93 m/s |
| body network (20) | 0.47 | 20 | 3.9e0 | 7.2e1 | 0.95 m/s |

- **Cost.** This is where the small scenes' picture turns: Newton is 14 times dearer per step than at 50
  pieces (222 ms per iteration), the network 1.3 times (24 ms per iteration). The network's step is 14 times
  cheaper than Newton's and 4.4 times cheaper than block descent's.
- **Convergence.** The network does not converge on this scene. Its median step-end residual is 3.9, six
  orders above Newton's, and in the traces from identical states of the Newton rollout it stops reducing the
  residual once the pile is forming: at steps 120 / 160 / 200 it sits at 43 / 8.0 / 8.5 after 20 iterations
  and 33 / 34 / 9.7 after 60, where Newton reaches 2.6e-10 / 7.5e-12 / 7.6e-12 and block descent
  0.23 / 5.6e-4 / 9.6e-7 in 60. More iterations do not help it. Block descent's own rollout is not
  converged either (median 11): its states drift from Newton's, and it does better from Newton's states.
- **Two things the traces point at, neither confirmed.** (1) The network's step start. At step 200 Newton
  starts from a residual of 0.40; the network, after its move of every contacting body towards the inertial
  target, starts from 7.8 and never gets back below that. That start is one of my design choices in the
  previous entry. (2) Scale. Training piles had 4–30 pieces in 1–3 layers; this is 500 in 8, in one world
  with a single step scale, while parts of the pile rest and others are still landing. The handoff's
  per-island scale ablation is the test of that.
- **The landing phase is hard for every solver.** In the traces at steps 20–80 none of the three gets the
  residual below 0.4–8 in 60 iterations, Newton included (it stalls), and at step 20 all three stop at the
  same 0.43. Not investigated; the Newton rollout's median stays small because most steps are not like that.
- **The scene is not at rest after 2 s** in any rollout, the reference included (pieces still at 0.86 m/s; they
  are dropped from 8 layers). So "settles" cannot be judged from this run; a longer one costs Newton
  about 28 minutes per 2 s.
- **Against the gate.** No intersections: passes. Rest within 20 iterations: fails, more clearly than on the
  small scenes. Residual per ms against block descent: the network's rollout has the lower median residual
  (3.9 against 11) at a quarter of the cost, but from identical states block descent reaches far lower
  residuals given 60 iterations and the network does not, so this is not a win. The pure network as trained
  remains a no-go; the result does say a solver with the network's per-step cost would matter at this size.
- Caveats: one scene, one seed, one set of weights; 2 s only. The pieces come down as a bed two or three
  deep over about 2 m, not a heap, so this is a wide shallow pile; a heaped one would need walls or a
  narrower drop. Videos are Godot recordings of the three rollouts on one camera (`pile500_solvers.mp4`,
  Blender and Godot transform checks pass on all three); the built-in renderer was skipped at this triangle
  count. They were recorded with `tools/dcc/godot_all.ps1` of the `phase1-dcc` branch: this branch's older
  copy wrote a 260-frame movie stuck on the first frame for one of the three.

## 2026-12-11 · Phase 2 · Why the network fails on the 500-piece pile: start move and step scale
- `configs/phase2_start_scale.yaml`, `experiments/phase2_start_scale.py`, output
  `results/2026-12-11_phase2_start_scale/` (`<scene>/metrics.json`, `<scene>/breakdown.json`,
  `<scene>/residual.png`, `summary.md`; rollouts and videos not tracked). No retraining: `base/weights.pt`
  in four variants, start move on / off × one step scale per world / per contact island. Scenes stack20,
  pile50, pile500 (20 / 50 / 500 bodies, 7,680 / 18,874 / 199,320 triangles), seed 0, dt 1/120, 240 steps,
  20 iterations, RTX 4000 Ada Laptop. Traces and the breakdown restart every variant from states of the
  earlier Newton rollouts (the scenes' `reference:` folders). 44 tests pass.
- **Step scale: confirmed as the cause on pile500.** With one scale for the world the network's step length
  runs up to its cap (4.25 mm) and sits there for every active body at all four probed steps. With one scale
  per island (93–117 islands, the largest 4 → 62 bodies as the bed forms) the median is 0.02–0.35 mm and at
  most 5 % of bodies are at the cap. Residual from identical Newton states, start → 20 → 60 iterations:

| step | world scale | island scale | Newton, 60 | block descent, 60 |
|---:|---|---|---:|---:|
| 120 | 69 → 42 → 55 | 69 → 0.85 → 4.8 | 2.6e-10 | 0.23 |
| 160 | 39 → 5.2 → 19 | 39 → 1.0 → 3.3e-2 | 7.5e-12 | 5.6e-4 |
| 200 | 7.8 → 12 → 9.6 | 7.8 → 9.2e-2 → 2.6e-3 | 7.6e-12 | 9.6e-7 |

  In the network's own rollout the median step-end residual goes from 3.9 to 0.36, at 0.43 s per step
  against 0.39 (the island search runs on the CPU). The residual is carried by few bodies: 90 % of its
  square sits in 2–22 of the 500 after 20 iterations, which is what one scale and one gradient
  normalization for the whole world cannot serve.
- **Start move: not the cause.** On pile500 it does raise the starting residual (step 200: 0.40 → 7.8), but
  with island scale the residual after 20 iterations is the same with and without it (9.2e-2 / 8.9e-2), and
  without it the rollouts are no better on any scene and worse on the stack (median residual 2.3e-2 against
  4.2e-4, top drift 15.9 mm against 2.2). It stays.
- **Small scenes** (median residual · fastest piece in the last 0.5 s):

| scene | world | world, no start | island | island, no start |
|---|---|---|---|---|
| stack20 | 4.2e-4 · 21 mm/s | 2.3e-2 · 34 mm/s | 4.0e-4 · 12 mm/s | 6.4e-3 · 10 mm/s |
| pile50 | 5.0e-2 · 351 mm/s | 4.9e-2 · 10 mm/s | 6.8e-3 · 2.1 mm/s | 4.8e-2 · 4.7 mm/s |
| pile500 | 3.9 · 0.71 m/s | 4.9 · 2.09 m/s | 0.36 · 1.32 m/s | 0.58 · 0.88 m/s |

  pile50 has 40–42 islands of at most 4 bodies; island scale brings its creep from hundreds of mm/s to
  2 mm/s. The Newton reference of pile50 is itself at 259 mm/s, so calmer than the reference is not shown to
  be more correct; it may be more damped.
- **Rollouts are not reproducible run to run**, seeds notwithstanding (not investigated; GPU scatter sums are
  the suspect). Two repeats of two variants: pile50 world 5.0e-2 / 1.6e-2 / 1.7e-2 with creep 351 / 376 /
  218 mm/s (the first evaluation had 1.2e-2 and 81); pile50 island 6.8e-3 / 6.4e-3 / 6.1e-3 with creep 2.1 /
  2.2 / 2.0. stack20 is one island, so its world and island runs are the same computation six times:
  residual 3.8e-4–5.7e-4, creep 12–23 mm/s, top drift 2.2–7.8 mm (11.1 in the first evaluation). So on
  stack20 the creep and drift columns above are noise between world and island, and single-run creep and
  drift figures in the previous entries carry this spread.
- **Still far from the gate.** Island scale at 20 iterations leaves pile500 at 0.36 (Newton 1.6e-6), and no
  variant does anything for the landing phase (steps 20–80: 0.4–10 after 60 iterations, as for Newton and
  block descent). The stretch part of the residual is of the size of the force part throughout, not the
  dominant one, so the analytic stretch step is not singled out. On stack20, from Newton states, the start
  move leaves a residual of 1e-3–4e-3 and the network's first 20 iterations raise it to 0.2–0.4 before
  bringing it to 3e-3–2e-2 by 60; not investigated.
- What this says for the next step: the handoff's world-versus-island ablation is decided in direction for
  evaluation, but these weights were trained with one scale per world of 4–30 pieces; the fair test is a
  run trained with island scale, and with larger piles among the training scenes.
- Video: `pile500_scale.mp4`, Godot recordings of Newton, world scale and island scale on one camera
  (Blender and Godot transform checks pass). Both network beds end tighter than Newton's, which spreads
  further; not measured.

## 2026-12-11 · Phase 2 · Retrained with one step scale per island: no gain
- Run `island` of `configs/phase2_body_gnn.yaml` (`train.scale_by: island`, all else as `base`), output
  `results/2026-12-11_phase2_body_gnn/island/` (`metrics.json`, `training.png`; weights not tracked);
  compared in `results/2026-12-11_phase2_start_scale/` as solver `gnn_island_trained`. 100,000 iterations
  in 4,196 s (42 ms per iteration), 0 bad states in 500 log intervals, mean alpha 0.984; median training
  residual over the last 10,000 iterations 2.2 (base 1.8). RTX 4000 Ada Laptop, seed 0, dt 1/120.
- **Result: the retrained network is not better, and on pile500 it is worse than the base weights with
  island scale switched on at evaluation.** Median step-end residual, 20 iterations, 240 steps:

| scene | base weights, island scale | trained with island scale |
|---|---:|---:|
| pile500 (two runs each) | 0.36, 0.21 | 2.1, 1.7 |
| pile50 (three runs each) | 6.8e-3, 6.4e-3, 6.1e-3 | 2.9e-3, 1.7e-3, 1.7e-3 |
| stack20 | 4.0e-4 | 2.0e-3, 1.0e-3 |

  The other benchmark scenes at 20 iterations (island-trained · base, first evaluation): drop 1.1e-7 ·
  4.3e-7, stack5 8.9e-6 · 8.2e-6, wall 6.3e-6 · 4.8e-6, hulls50 5.6e-4 · 7.5e-4: the same within what
  repeats have shown. Zero penetration everywhere.
- From identical Newton states on pile500 (start → 20 → 60 iterations): step 120 69 → 6.4 → 0.43, step 160
  39 → 0.72 → 3.4e-2, step 200 7.8 → 9.3 → 13 (base weights with island scale: 7.8 → 9.2e-2 → 2.6e-3). At
  step 200 after 20 iterations 90 % of the squared residual is in 2 bodies.
- One run of stack20y fell over (top box 1.6 m away); two repeats stood (drift 4.9 and 5.1 mm, residual
  4.3e-4 and 4.0e-4). One collapse in three is recorded, not explained. pile50 has one piece at 0.677 m/s in
  the last 0.5 s in all three runs (base weights with island scale: 2 mm/s).
- A lead from the breakdown: right after the start move the residual is almost all stretch (pile500 step
  200: force 2.1, torque 0.66, stretch 70). The move adds h·v to all of q, the rotation rows included, so
  it deforms the bodies; a rigid start move would not. One iteration's stretch step removes it, so it is
  untidy, not shown to be harmful.
- Reading: the scale per island matters at evaluation (previous entry) but training with it on scenes of
  4–30 pieces does not teach the network large piles. The handoff's world-versus-island ablation is done:
  island at evaluation helps, island in training does not on these training scenes. Not tried: larger
  piles in training.
- Next: the handoff's fallback, a hybrid of network iterations followed by a few block-descent iterations,
  since the residual the network leaves sits in a handful of bodies and block descent solves bodies exactly.

## 2026-12-11 · Phase 2 · Hybrid fallback: network iterations, then block descent
- `configs/phase2_hybrid.yaml`, `experiments/phase2_hybrid.py` (benchmark loop; new solver kind `hybrid`),
  output `results/2026-12-11_phase2_hybrid/` (`<scene>/metrics.json`, `<scene>/residual.png`,
  `summary.md`; rollouts not tracked, no videos made). Base weights, step scale per island. `hA_B` = A
  network iterations then at most B block-descent iterations (tol 1e-6); `blockN` = block descent alone,
  at most N. stack20 / pile50 / pile500 = 20 / 50 / 500 bodies, 7,680 / 18,874 / 199,320 triangles; seed 0,
  dt 1/120, 240 steps, RTX 4000 Ada Laptop. One run each.
- Mean ms per step · median step-end residual · fastest body in the last 0.5 s (mm/s):

| solver | stack20 | pile50 | pile500 |
|---|---|---|---|
| block50 | 4246 · 4.0e-3 · 0.7 | 1009 · 8.7e-7 · 135 | 2892 · 2.5e-2 · 951 |
| block20 | 3953 · 8.4e-3 · 0.1 | 573 · 9.0e-7 · 56 | 1177 · 1.4e-1 · 602 |
| block10 | 2445 · 7.1e-4 · 0.0 | 338 · 1.4e-3 · 3.5 | 576 · 6.6e-1 · 1508 |
| network 20 | 279 · 3.9e-4 · 16 | 330 · 6.7e-3 · 32 | 789 · 3.6e-1 · 784 |
| h10_5 | 388 · 9.3e-4 · 25 | 362 · 2.6e-4 · 240 | 706 · 5.2e-1 · 934 |
| h10_10 | 656 · 1.1e-3 · 36 | 526 · 3.8e-4 · 24 | 1061 · 7.5e-1 · 958 |
| h20_5 | 561 · 1.0e-4 · 14 | 489 · 2.2e-4 · 14 | 1048 · 8.4e-2 · 626 |
| h20_10 | 879 · 1.8e-4 · 21 | 560 · 1.6e-6 · 521 | 1290 · 2.3e-2 · 1150 |

- **Is the hybrid faster than block descent alone?** pile500: yes at the low-residual end, h20_10 reaches
  block50's residual (2.3e-2 against 2.5e-2) in 0.45 of its time; h20_5 is a little ahead of block20 on
  both. pile50: a tie (h20_10 and block20 both about 1e-6 at about 570 ms). stack20: the hybrid is 4–7
  times cheaper per step at a lower residual, because block descent's line search is expensive on the stack.
- **But the hybrid does not hold the stack still.** Block descent alone leaves the top box within 0.7 mm
  and under 1 mm/s; every variant with network iterations drifts 2.6–13 mm at 14–36 mm/s. The block
  iterations do not undo what the network iterations do to a resting stack (previous entries: from a
  converged start the network's first 20 iterations raise the residual from 1e-3 to 0.2–0.4).
- Timings in this run are slower than earlier ones for the same solvers (network 20 on pile500: 789 ms
  against 430; block50: 2892 against 2077), cause not known; compare within the table only. Residuals are
  single runs with the run-to-run spread recorded earlier; block10 beating block50 on stack20 is that.
- **Gate, as it stands.** Zero intersections: pass. Lower residual per ms than block descent: pass for the
  hybrid on stack20 and pile500, tie on pile50. Stack and pile at rest within 20 iterations: fail; the
  20-stack creeps with any network iterations, and pile500 is not at rest after 2 s in any solver, Newton
  included, so it cannot be judged there. Open lead: why the network disturbs a body that is already at rest.

## 2026-12-12 · Phase 2 · The network does not disturb bodies at rest; the 20-stack is under-converged
- `configs/phase2_rest.yaml`, `experiments/phase2_rest.py`, output `results/2026-12-12_phase2_rest/`
  (`metrics.json`; rollouts not tracked). Base weights, island scale, 20 iterations, stack5 / stack20 /
  pile50 (5 / 20 / 50 bodies, 1,920 / 7,680 / 18,874 triangles), seed 0, dt 1/120, 240 steps, three runs of
  each variant, RTX 4000 Ada Laptop. Per-iteration residuals of the last 120 steps of the network's own
  rollouts; variant `best` returns the lowest-residual iterate of a step (`keep_best`, new solver option).
- **My suspicion from the hybrid entry was wrong.** In its own rollouts the network lowers the residual in
  every at-rest step (the last iterate is above the start in 0 % of steps, 3 % in one pile50 run). Median
  at rest, start → after 20: stack5 1.8e-4 → 5.8e-6, stack20 3.6e-3 → 2.6e-4, pile50 1.7e-3..5.4e-3 →
  5e-5..1e-4. The rise seen earlier (1e-3 → 0.2–0.4) happens only when the network is restarted with its
  default step length on Newton's states, which is not what a rollout does: the step length carries over.
- `keep_best` changes nothing (stack20 creep 15–18 mm/s and drift 11–14 mm against 16–19 and 5–13), as it
  must when the last iterate is the best one. Kept as an option; not a remedy.
- What is left: stack5 reaches 6e-6 and does not creep (0.1 mm/s, 0.24 mm, identical in three runs);
  stack20 is still falling at iteration 20 (about 13 % per iteration over the last ten) and creeps. The
  20-stack's creep is unfinished convergence, not overshoot. Hypothesis, not tested: with 2 aggregation
  steps per iteration, information crosses a 20-high chain slowly; the handoff's depth ablation tests it.
- pile50 across six runs: creep 2–5 mm/s in five, 43 in one.
- Next: stack20 at 60 and 100 iterations (does the creep go when the residual does?), then run `depth4`.

## 2026-12-12 · Phase 2 · Longer budgets on the 20-stack, and four aggregation steps (run `depth4`)
- Budgets: base weights, island scale, stack20 (20 bodies, 7,680 triangles), 240 steps, dt 1/120, one run
  each: 60 iterations 1.7e-5 median residual, creep 3.3 mm/s, top drift 2.7 mm; 100 iterations 1.7e-5,
  2.6 mm/s, 1.3 mm (20 iterations, many runs: 3.8e-4–5.7e-4, 12–23 mm/s, 2–13 mm; Newton 4.1e-8, 1.6 mm/s,
  0.61 mm). The creep goes with the residual: confirmed as unfinished convergence. No output folder kept.
- Run `depth4` of `configs/phase2_body_gnn.yaml` (`network.depth: 4`, all else as `base`, world scale in
  training), output `results/2026-12-12_phase2_body_gnn/depth4/` (`metrics.json`, `training.png`); with
  island scale it is solver `gnn_depth4_island` in `results/2026-12-11_phase2_start_scale/`. 100,000
  iterations in 4,516 s, 0 bad states. RTX 4000 Ada Laptop, seed 0, 20 iterations at evaluation.
- Median residual · creep (mm/s), island scale, three runs of depth4 against the base weights' runs:

| scene | base, island scale | depth4, island scale |
|---|---|---|
| stack20 | 3.8e-4–5.7e-4 · 12–23 | 1.3e-4, 2.2e-4, 1.4e-4 · 12, 21, 15 |
| pile50 | 6.1e-3–6.8e-3 · 2.0–2.2 | 3.1e-3, 2.7e-3, 3.3e-3 · 2.7, 3.1, 4.6 |
| pile500 (one run) | 0.36, 0.21 · not at rest | 0.23 · not at rest |

  With world scale (the run's own evaluation, one run): stack20 1.0e-4 · 6.8 with 0.80 mm top drift,
  stack20y 7.4e-5 · 6.8 with 1.42 mm, stack5 4.5e-6, wall 7.9e-6, drop 3.7e-7, hulls50 7.1e-4, pile50
  1.6e-2. Zero penetration in every run.
- Reading: four aggregation steps lower the residual about 3 times on the 20-stack and 2 times on pile50,
  repeatably, and do nothing for pile500 (traces from Newton states at step 200: 7.8 → 0.11 → 3.8e-3, as
  for the base weights). The stack's creep is not repeatably better: 6.8 mm/s in one run, 12–21 in three.
  A 3-fold lower residual at 20 iterations is not the 20-fold that 60 iterations give.
- Per-step times of this run's evaluations (205–320 ms) are lower than the base network's earlier ones
  although the network is deeper; timings between sessions are not comparable (seen before), not chased.
- Gate: unchanged. No intersections; faster than block descent as a hybrid on two scenes of three; a
  20-stack at rest in 20 iterations is not reached (needs about 60 with these weights).

## 2026-12-12 · Phase 2 · Larger training scenes (run `big4`)
- Run `big4` of `configs/phase2_body_gnn.yaml`: as `depth4`, with training stacks up to 40 bodies and piles
  up to 120 pieces in up to 6 layers (spacing 3.0), scenes drawn once. Output
  `results/2026-12-12_phase2_body_gnn/big4/` (`metrics.json`, `training.png`); with island scale it is solver
  `gnn_big4_island` in `results/2026-12-11_phase2_start_scale/`. 100,000 iterations in 4,228 s (a smoke test
  shared the GPU for a few minutes), 0 bad states. RTX 4000 Ada Laptop, seed 0, 20 iterations at evaluation,
  240 steps, dt 1/120.
- Median residual · creep (mm/s), island scale, three runs each:

| scene | depth4, island scale | big4, island scale |
|---|---|---|
| stack20 | 1.3e-4, 2.2e-4, 1.4e-4 · 12, 21, 15 | 1.8e-4, 4.1e-4, 2.5e-4 · 8, 18, 10 |
| pile50 | 3.1e-3, 2.7e-3, 3.3e-3 · 2.7, 3.1, 4.6 | 3.0e-3, 2.9e-3, 2.6e-3 · 204, 46, 204 |
| pile500 (one run) | 0.23 · not at rest | 0.32 · not at rest |

  With world scale (the run's own evaluation, one run): stack20 3.2e-4 · 13.9 with 5.1 mm top drift, stack20y
  1.3e-4 · 6.1 with 3.3 mm, stack5 7.7e-6, wall 8.8e-6, drop 3.5e-7, hulls50 7.1e-5 (depth4 7.1e-4), pile50
  3.1e-3 (depth4 1.6e-2). Zero penetration in every run.
- pile500 traces from Newton states (start → 20 → 60 iterations): step 200 7.8 → 8.7e-2 → 1.2e-3 (depth4
  0.11 → 3.8e-3); step 80, in the landing phase, 110 → 8.0 → 11.
- Reading: larger training scenes do not help the scenes of the gate. The 20-stack is the same within run
  to run spread, pile500 is the same, and pile50 keeps its residual but moves more at the end (46–204 mm/s
  against 3–5; Newton's own pile50 run has 259, so this is a different rollout, not a failure). The gain is
  with world scale on piles and hulls (5 to 10 times lower residual), which island scale already gave.
- Gate: unchanged. Next: run `fresh4` (as `big4`, one training batch replaced every 5,000 iterations).

## 2026-12-12 · Phase 2 · Fresh training scenes (run `fresh4`)
- Run `fresh4` of `configs/phase2_body_gnn.yaml`: as `big4`, with one of the two training batches replaced
  by newly drawn scenes every 5,000 iterations (19 replacements, 267–736 bodies per batch). Output
  `results/2026-12-12_phase2_body_gnn/fresh4/` (`metrics.json`, `training.png`); with island scale it is
  solver `gnn_fresh4_island` in `results/2026-12-11_phase2_start_scale/`. 100,000 iterations in 5,048 s,
  0 bad states. RTX 4000 Ada Laptop, seed 0, 20 iterations at evaluation, 240 steps, dt 1/120.
- Median residual · creep (mm/s), island scale, three runs each:

| scene | depth4 | big4 | fresh4 |
|---|---|---|---|
| stack20 | 1.3e-4, 2.2e-4, 1.4e-4 · 12, 21, 15 | 1.8e-4, 4.1e-4, 2.5e-4 · 8, 18, 10 | 1.6e-4, 8.6e-5, 1.3e-4 · 7.3, 4.1, 7.0 |
| pile50 | 3.1e-3, 2.7e-3, 3.3e-3 · 2.7, 3.1, 4.6 | 3.0e-3, 2.9e-3, 2.6e-3 · 204, 46, 204 | 3.3e-3, 1.5e-3, 2.0e-3 · 34, 32, 109 |
| pile500 (one run) | 0.23 | 0.32 | 0.26 |

  stack20 top drift with fresh4: 6.3, 1.8, 5.2 mm. With world scale (the run's own evaluation, one run):
  stack20 1.4e-4 · 4.8 with 3.6 mm drift, stack20y 6.8e-5 · 4.0 with 1.2 mm, stack5 4.6e-6, wall 4.4e-6
  (drift 0.96 mm; big4 24.5 mm), drop 2.6e-7, pile50 2.7e-3, hulls50 3.0e-3 (big4 7.1e-5). Zero penetration
  in every run.
- Reading: fresh scenes give the lowest stack creep so far at 20 iterations (4–7 mm/s in four runs, against
  8–21 for the two runs before it), with residuals at the low end of the earlier range. It is a gain of
  about 2 times, from three or four noisy runs; Newton's stack has 1.6 mm/s and 0.61 mm drift, and the base
  weights reach 3.3 mm/s only at 60 iterations. pile50 and pile500 are unchanged; hulls50 with world scale
  is worse than big4.
- Gate: unchanged. Training-set changes (island scale, larger scenes, fresh scenes) and depth 4 together
  moved the 20-stack residual about 3 times and the creep about 3 times; the gate needs about 20 times.

## 2026-12-12 · Phase 2 gate · Closing run: hybrid with the `fresh4` weights; owner accepts the hybrid
- `configs/phase2_gate.yaml`, `experiments/phase2_gate.py`, output `results/2026-12-12_phase2_gate/`
  (`summary.md`, per scene `metrics.json`, `residual.png`, one mp4 per solver; `<scene>_gate.mp4` shows block
  descent 50, network 20 and hybrid 20+10 side by side). Weights
  `results/2026-12-12_phase2_body_gnn/fresh4/weights.pt`, step scale per island. 240 steps, dt 1/120, seed 0,
  one run each, RTX 4000 Ada Laptop. stack20 20 bodies / 7,680 triangles, pile50 50 / 18,874, pile500
  500 / 199,320.
- Mean ms per step · mean iterations · median residual · creep (mm/s); top drift (mm) for the stack:

| solver | stack20 | pile50 | pile500 |
|---|---|---|---|
| block descent, cap 50 | 3583 · 49.8 · 4.1e-3 · 0.3; 0.26 | 694 · 24.8 · 9.3e-7 · 223 | 2335 · 45.1 · 2.2e-2 · 1035 |
| block descent, cap 20 | 3974 · 19.9 · 8.4e-3 · 0.1; 0.01 | 480 · 18.0 · 9.8e-6 · 138 | 993 · 18.7 · 7.1 · 1372 |
| network, 20 | 226 · 20 · 1.6e-4 · 7.2; 5.60 | 245 · 20 · 8.5e-4 · 19 | 691 · 20 · 1.9e-1 · 869 |
| hybrid, 20 + up to 5 | 549 · 25.0 · 5.9e-5 · 11.4; 1.97 | 345 · 23.8 · 9.6e-7 · 8.9 | 918 · 24.6 · 4.2e-2 · 867 |
| hybrid, 20 + up to 10 | 860 · 30.0 · 2.4e-5 · 5.3; 3.61 | 386 · 25.4 · 7.8e-7 · 4.7 | 1147 · 29.0 · 1.7e-2 · 1464 |

  Zero penetration in every run.
- Gate criteria: (1) zero intersections: met. (2) Lower residual per ms than block descent: met by the
  hybrid on all three scenes (stack20 70 to 170 times lower residual in 4 to 7 times less time than block
  descent at cap 50; pile50 the same residual in half the time; pile500 the same residual in half the
  time). (3) A 20-stack and a 500-pile at rest with no creep in 20 iterations: not met. The stack creeps
  5–11 mm/s with 2–4 mm top drift in the hybrid (Newton 1.6 mm/s, 0.61 mm; block descent alone holds it
  at 0.1–0.3 mm/s but at a 100 times higher residual and 4 to 7 times the cost); pile500 is not at rest in
  2 s with any solver, Newton included.
- Block descent's stack20 time (3.6–4.0 s per step, cap 20 slower than cap 50) is out of line with the
  earlier session (block10 2.4 s); timings are single runs and not comparable between sessions.
- Owner decision, 2026-12-12: the network alone is a no-go at 20 iterations; the hybrid is accepted as the
  Phase 2 result (HANDOFF's fallback), `fresh4` weights as default, fresh training scenes kept for later
  retraining. Phase 2 closed; Phase 3 next. Carried forward: stack creep in the hybrid, run-to-run
  non-reproducibility, the start move's stretch artifact, a longer pile500 run to judge rest.

## 2026-12-12 · Phase 3 · Glue and spring constraints, reference solvers
- Branch `phase3-constraints`. Energy `rodeo/constraints/anchor.py` (position term with rest length, damping,
  rotation term, world anchors; breaking between steps on force or torque; feedback force, distance, torque,
  angle), added to the step energy in `AbdProblem`. `tests/test_constraints.py`: gradient and Hessian against
  finite differences, PSD projection, rigid-motion invariance, breaking, and with Newton: static stretch
  m·g/k, the implicit-Euler period, a glued pair that holds or breaks. 55 tests pass (11 new).
- `configs/phase3_glue.yaml`, `experiments/phase3_glue.py`, output `results/2026-12-12_phase3_glue/`
  (`summary.md`, per scene `metrics.json`, `constraints.png`, mp4 and npz per solver). Scenes
  (`rodeo/scenes/fracture.py`): a 60-piece Voronoi slab 1.2 × 0.8 × 0.12 m with 5 mm gaps, glued across
  every gap (stiffness 2e8 N/m³ of facing area) and to the ground at its base, hit by a 12.6 kg ball at
  6 m/s, with glue strength 20 kPa (`wall_break`) or none (`wall_hold`); seven boxes on springs
  (400 N/m, 2 N·s/m). 240 steps, dt 1/120, seed 0, one run each, RTX 4000 Ada Laptop.

| scene | bodies · triangles · constraints | solver | ms/step | iterations | median residual | broken | largest stretch of an intact bond |
|---|---|---|---|---|---|---|---|
| wall_break | 61 · 31,050 · 225 | Newton | 275 | 6.8 | 9.4e-8 | 115 | 0.39 mm |
| wall_break | | block descent | 1886 | 50.0 | 2.6e-2 | 118 | 0.27 mm |
| wall_hold | 61 · 31,050 · 225 | Newton | 151 | 4.0 | 2.0e-8 | 0 | 0.72 mm |
| wall_hold | | block descent | 1651 | 50.0 | 1.8e-2 | 0 | 0.79 mm |
| springs | 7 · 84 · 7 | Newton | 626 | 13.6 | 4.2e-8 | 0 | (springs: 229 mm) |
| springs | | block descent | 763 | 16.1 | 4.7e-7 | 0 | (229 mm) |

  Zero penetration in every run.
- Glue holds and breaks as built, but `wall_break` is not yet a convincing break: half the bonds break at
  impact (first at step 5) and the loose pieces stay stacked where they were, the ball bounces off.
- Limit 1, hard impacts: with a 21 kg ball at 12 m/s Newton stalls at impact (line search fails), pairs end
  at zero distance, the truncation fraction drops to 1e-7 and from step ~85 nothing moves (the wall hangs
  in the air). Probes over 120 steps (speed · strength → bonds left · stalled steps): 6 m/s · 20 kPa →
  110 · 2; 8 · 20 → 45 · 11; 5 · 10 → 42 · 3; 8 · 40 → 210 · 2. The penalty contact (stiffness 1e5, radius
  2 mm) cannot absorb the impact energy; contact is then held by truncation alone. To fix before the
  impact tests of the handoff (glass drop, slab under a weight).
- Limit 2, block descent with glue: 50 iterations per step and a residual 1e5 to 1e6 times Newton's on
  both wall scenes (without glue it converged in 20–45 on piles). Matters for the hybrid, whose last
  iterations are block descent.
- Per-step time of the 7-body spring rig (626 ms) is out of line with its size; not looked at.
- Next: the two limits; then glue edges as network input and retraining; then hard and soft constraints.

## 2026-12-12 · Phase 3 · The impact limit: two causes, fixed for the reference solver
- Cause 1, force ceiling: NeDO's contact energy k·pen³/(3r) has a largest force k·r per contact point
  (1e5 · 2 mm = 200 N). Stopping 21 kg at 12 m/s within a step needs about 30 kN; the truncation alone then
  holds the ball, gaps shrink towards zero and the truncation fraction ends near 1e-7 for good.
- Cause 2, line search: body-level truncation cuts coupled bodies back by different fractions, and the cut
  step can be an ascent direction although the Newton direction descends. Measured on failing steps
  (contact stiffness 1e7): g·d −717, g·(α∘d) +1.3, energy rising at every step size, while one common
  fraction descends. The solver then stopped the step as "stalled" (30 of 120 steps at 1e7).
- Fix: `globalized_update(..., groups=)` in `rodeo/solvers/common.py` retries a failed backtracking with one
  fraction per group of coupled bodies (connected components of the Hessian's body pairs,
  `coupled_groups`); used by Newton and block descent. `tests/test_line_search.py` (3 tests); 58 tests pass.
  For the Phase 3 scenes: contact stiffness 1e6 and up to 300 Newton iterations (`configs/phase3_glue.yaml`).
- Probes, glued wall, Newton, 120 steps, with the fallback (ball · contact stiffness · iteration cap →
  stalled · at the cap · bonds left of 225): 12 m/s 21 kg · 1e5 · 50 → 0 · 30 · 6; same · 1e6 · 50 →
  0 · 54 · 5; same · 1e7 · 50 → 0 · 77 · 0; same · 1e6 · 300 → 0 · 10 · 25; 6 m/s 12.6 kg · 1e5 · 50 →
  0 · 25 · 5; same · 1e6 · 300 → 0 · 2 · 49. Before the fallback the 6 m/s case had 2 stalled steps and
  110 bonds left: the number of broken bonds follows the convergence of the impact steps.
- Rerun of `results/2026-12-12_phase3_glue/` with Newton (240 steps, 6 m/s, 12.6 kg ball, strength 20 kPa;
  `summary.md` and the mp4s are of this run; the block-descent entries in `metrics.json` are of the
  earlier settings):

| scene | ms/step | iterations (mean, max) | median residual | broken | largest stretch of an intact bond |
|---|---|---|---|---|---|
| wall_break | 1356 | 25.1, 300 | 8.9e-7 | 182 of 225 | 0.34 mm |
| wall_hold | 346 | 7.3, 300 | 2.0e-8 | 0 | 1.00 mm |
| springs | 638 | 13.5 | 3.8e-8 | 0 | (springs) |

  Zero penetration. `wall_break` now breaks and falls into a pile (video); the largest step-end residual is
  33 (relative), on impact steps that reach the cap of 300.
- Open: a few impact steps still end at the cap; bonds break on states of unconverged steps (a rule
  "break only after a converged step" is a candidate); stiffness 1e6 is not what the network was trained
  with; the common fraction of a large glued group is small, which is what costs the iterations.

## 2026-12-12 · Phase 3 · Block descent with glue: the sweep replaced by conjugate gradients
- Question: why does block descent not converge on glued bodies (50 iterations per step, residual 1e5–1e6
  times Newton's)? Branch `phase3-constraints`, RTX 4000 Ada 12 GB, dt 1/120, 61 bodies, 31,050 triangles,
  225 glue constraints, contact stiffness 1e6, seed 0.
- Cause: one coloured Gauss–Seidel sweep per iteration passes information one body per pass, and glue
  couples the whole wall. Measured on the Newton system of `wall_hold` (condition number 1.1e5), linear
  residual after n inner passes, step 45: sweep 1 → 0.45, 100 → 0.28, 400 → 0.073; conjugate gradients with
  the per-body blocks as preconditioner 20 → 0.19, 50 → 0.020, 100 → 4.3e-5. Same picture on `wall_break`
  (steps 40, 60, 100; 10 clusters).
- Change (`rodeo/solvers/block_descent.py`): `inner: cg` solves the same block system by preconditioned
  conjugate gradients (`cg_solve`, up to 30 inner iterations or linear residual 1e-2), an inexact Newton
  step. The preconditioner is the per-body blocks plus `ClusterCorrection`: every glued cluster (connected
  component of active constraints) moves as one affine body, solved exactly, applied multiplicatively
  (clusters, blocks, clusters). The default `inner: sweep` is unchanged, so Phases 1–2 are untouched.
  `tests/test_block_cg.py` (6 tests); 64 tests pass.
- Result, `results/2026-12-12_phase3_glue/` (240 steps; `block` = old sweep, 50 iterations; `block_cg` cap 300):

| scene | solver | ms/step | iterations | median residual | broken |
|---|---|---|---|---|---|
| wall_break | newton | 1592 | 27.3 | 7.7e-7 | 189 of 225 |
| wall_break | block | 1972 | 50.0 | 2.7e-2 | 143 |
| wall_break | block_cg | 2278 | 29.0 | 1.4e-6 | 187 |
| wall_hold | newton | 418 | 6.3 | 2.1e-8 | 0 |
| wall_hold | block | 1850 | 50.0 | 1.7e-2 | 0 |
| wall_hold | block_cg | 612 | 8.0 | 4.2e-7 | 0 |
| springs | newton | 339 | 13.5 | 3.8e-8 | 0 |
| springs | block | 521 | 16.9 | 4.1e-7 | 0 |
| springs | block_cg | 519 | 13.6 | 3.1e-7 | 0 |

  Zero penetration everywhere. Limit 2 is closed for the reference solver: `block_cg` reaches Newton's
  iteration counts and bond counts. Newton's own bond count moved 182 → 189 between two runs of the same
  settings (rollouts are not reproducible run to run), so 187 against 189 is within that spread.
- Not shown: a gain from the cluster correction at the level of whole steps. 90-step probe, outer
  iterations and ms/step with and without it: `wall_hold` 12.2 · 1021 against 14.3 · 846; `wall_break`
  35.1 · 3058 against 33.1 · 2283. It halves the inner iterations on the linear system but costs two more
  products per inner iteration; at 61 bodies that does not pay. Kept on (`clusters: true`), to be
  re-measured on a larger wall. 10 inner iterations are too few (24.1 outer on `wall_hold`).
- Open: `block_cg` is slower than dense Newton at this size (the dense solve of a 732² matrix is cheap);
  its case is scenes of hundreds of bodies, not yet run with glue. The hybrid (network, then this finisher)
  is not run: the network has no constraint input yet. The spring rig costs 340–520 ms/step for 7 bodies,
  still unexplained.

## 2026-12-13 · Phase 3 · Body network retrained with constraints as input (run `glue4`)
- `configs/phase3_body_gnn.yaml` run `glue4`, `experiments/phase2_train.py`, output
  `results/2026-12-12_phase3_body_gnn/glue4/` (`train.jsonl`, `training.png`, `eval.json`, `metrics.json`,
  one mp4 per evaluation scene). Width 96, depth 4, constraint channels on (21 node, 6 edge channels);
  100,000 iterations, 2 batches of 16 worlds, 35% of worlds glued slabs or spring rigs
  (`rodeo/scenes/worlds.py`), contact stiffness 1e6, step scale per island, seed 0. 5,931 s on the
  RTX 4000 Ada Laptop, 0 bad worlds. Batches of 240–540 bodies, 43k–123k triangles. 71 tests pass.
- Glue scenes, `configs/phase3_glue.yaml` solvers `gnn20` (network, 20 iterations) and `hybrid10` (network 20,
  then `block_cg` up to 10), added to `results/2026-12-12_phase3_glue/` (240 steps, dt 1/120, one run each;
  61 bodies / 31,050 triangles / 225 constraints for the walls, 7 bodies / 7 constraints for the springs):

| scene | solver | ms/step | iterations | median residual | broken |
|---|---|---|---|---|---|
| wall_break | newton | 1592 | 27.3 | 7.7e-7 | 189 of 225 |
| wall_break | block_cg | 2278 | 29.0 | 1.4e-6 | 187 |
| wall_break | gnn20 | 448 | 20 | 2.6e-2 | 123 |
| wall_break | hybrid10 | 1110 | 27.1 | 8.5e-7 | 213 |
| wall_hold | newton | 418 | 6.3 | 2.1e-8 | 0 |
| wall_hold | block_cg | 612 | 8.0 | 4.2e-7 | 0 |
| wall_hold | gnn20 | 440 | 20 | 1.7e-2 | 0 |
| wall_hold | hybrid10 | 815 | 23.5 | 2.3e-7 | 0 |
| springs | newton | 339 | 13.5 | 3.8e-8 | 0 |
| springs | gnn20 | 656 | 20 | 2.3e-4 | 0 |
| springs | hybrid10 | 759 | 22.1 | 3.3e-8 | 0 |

  Zero penetration everywhere. The network alone does not resolve stiff glue: its residual equals the old
  sweep's (2e-2) and it breaks 123 bonds where the converged solvers break 187–189. The hybrid reaches the
  reference residual on all three scenes. It breaks 213 bonds on `wall_break`, outside the 182–189 seen from
  Newton; one run, cause not examined. Speed: the hybrid beats Newton only on `wall_break` (1110 against
  1592 ms); on `wall_hold` and the springs Newton is about twice as fast, because 20 network iterations cost
  about 440 ms at this size, as much as a whole Newton step. Rows from the earlier entry (newton, block_cg)
  were timed in a different session.
- Gate scenes at stiffness 1e6, `configs/phase3_stacks.yaml`, `experiments/phase3_stacks.py`, output
  `results/2026-12-12_phase3_stacks/` (240 steps; `gnn20_p2` = Phase 2 weights `fresh4`, trained at 1e5;
  `h20_10` = network 20 + sweep 10; `h20_cg10` = network 20 + `block_cg` 10; stack20 20 bodies / 7,680
  triangles, pile50 50 / 18,874). ms/step · iterations · median residual · creep (mm/s) · top drift (mm):

| solver | stack20 | pile50 |
|---|---|---|
| newton | 459 · 3.8 · 5.8e-7 · 0.8 · 0.58 | 804 · 19.1 · 3.6e-8 · 4.2 |
| gnn20_p2 | 389 · 20 · 8.1e3 · 6140 · 415 (falls) | 252 · 20 · 2.1e-3 · 31 |
| gnn20 | 337 · 20 · 1.9e-3 · 22 · 3.54 | 268 · 20 · 5.0e-3 · 25 |
| h20_10 | 722 · 30.0 · 1.0e-3 · 55 · 17.8 | 552 · 27.2 · 9.6e-7 · 67 |
| h20_cg10 | 519 · 23.6 · 3.2e-7 · 12 · 2.52 | 371 · 23.3 · 5.9e-8 · 3.0 |

  Zero penetration. The Phase 2 network cannot be used at 1e6 (the stack falls); the retrain was needed.
- The retrained network alone is not reliable on the 20-stack: it held in this run (3.5 mm drift) and fell
  in the `--eval` run of the same scene and weights (651 mm drift, 0.217 mm penetration, median residual
  1e4), and the training checkpoints alternate between residuals of 1e-3 and 1e4 on both stacks. Its
  largest residual in the run that held is 2.8e3. Other `--eval` scenes (20 iterations): drop 1.9e-7,
  stack5 1.7e4 (19 mm drift), stack20y 1.0e-3, wall 7.2e-6, pile50 6.5e-3, hulls50 1.1e-2.
- With the CG finisher the hybrid holds the stack at Newton's residual (2.5 mm drift, 12 mm/s creep; Phase 2
  hybrid at 1e5: 3.6 mm, 5.3 mm/s) and is the better finisher on both scenes; the sweep finisher leaves
  the stack at 1e-3. On pile50 the hybrid takes 371 ms against Newton's 804 at the same residual; on
  stack20 Newton is faster (459 ms, 3.8 iterations at this stiffness).
- Open: the network's bimodal behaviour on stacks at 1e6 (not examined; the hybrid was run once per scene, so
  whether it always recovers a bad network start is not shown); the 213 bonds; a network iteration costs
  about 22 ms regardless of scene size, which sets a floor of about 440 ms per step that small scenes do
  not repay; larger glued scenes (hundreds of bodies), where the hybrid should pay, are not run.
- `experiments/phase3_glue.py`: `summary.md` now lists every rollout on record, not only the solvers of the
  last invocation.

## 2026-12-13 · Phase 3 · The stack instability: the stretch step ignored contact stiffness
- Symptom (previous entry): the network alone holds or drops the 20-stack at contact stiffness 1e6 from run
  to run. Per-iteration trace (scratch diagnostic, `glue4` weights, 20 iterations, 240 steps): from time
  step 2 on the iteration is a two-cycle. Residual alternates 1e4 ↔ 1e5, force norm 50 ↔ 1e5, orthogonality
  residual 6e-4 ↔ 2e-2, while the network's own moves are 1e-5 to 1e-7 m. 103 and 212 of 240 steps end
  with a residual above 100 times the force scale in two runs of the same settings (drift 1233 and 761 mm).
- Cause: `stretch_step` solves the stretch block against the orthogonality energy alone (8 κV), written
  when contact stiffness on the stretch was 2–4 decades smaller. At 1e6 on a loaded stack it is not; the
  step overshoots, squashes the body by about 2%, and the next iteration undoes it. Halving the step
  (`stretch_damping` 0.5 or 0.25) removes every bad step, which confirms it. The run-to-run difference is
  the known non-reproducibility amplified by an unstable iteration.
- Fix: `rodeo/nn/rigid_basis.py::stretch_step_coupled`, the 6×6 Newton step on the stretch with the body's
  whole 12×12 Hessian block (inertia, orthogonality, contact, constraints) projected on the stretch
  directions. `BodyGNNSolver(stretch="coupled")` is the new default (`"orth"` keeps the old step); the
  block is re-evaluated when the contact snapshot changes (`stretch_every` for a fixed interval).
  `tests/test_stretch_step.py` (3 tests: reduces to the old step with orthogonality alone; stationary for
  the quadratic model; shorter with added stiffness). 74 tests pass.
- stack20 diagnostic with the fix, four runs: 0 bad steps of 240, orthogonality residual at most 2.5e-4,
  drift 3.9–7.0 mm, 375–396 ms/step (Hessian every iteration 497–579, once per time step 266).
- Scenes, added to `results/2026-12-12_phase3_stacks/` and `results/2026-12-12_phase3_glue/` as solvers with
  suffix `c` (the earlier rows are kept and marked `stretch: orth` in the configs). `glue4` weights, which
  were trained with the old step. ms/step · iterations · median residual · creep (mm/s) · top drift (mm):

| solver | stack20 | pile50 |
|---|---|---|
| gnn20_p2c (Phase 2 weights) | 305 · 20 · 1.6e-3 · 8.7 · 4.67 | 404 · 20 · 7.3e-3 · 430 |
| gnn20c | 366 · 20 · 1.9e-3 · 22 · 7.89 | 392 · 20 · 2.1e-3 · 39 |
| h20_cg10c | 525 · 23.5 · 3.6e-7 · 16 · 5.46 | 504 · 23.8 · 1.4e-7 · 2.0 |

  The Phase 2 network holds the stack at 1e6 with the fix (it fell without). Largest residual of a step on
  stack20: 23 (network alone) against 2.8e3 to 5.3e4 before.

| scene | solver | ms/step | iterations | median residual | broken |
|---|---|---|---|---|---|
| wall_break | gnn20c | 556 | 20 | 1.2e-2 | 134 of 225 |
| wall_break | hybrid10c | 1211 | 28.4 | 3.8e-2 | 221 |
| wall_hold | gnn20c | 524 | 20 | 1.8e-2 | 0 |
| wall_hold | hybrid10c | 799 | 23.4 | 2.3e-7 | 0 |
| springs | gnn20c | 831 | 20 | 2.2e-4 | 0 |
| springs | hybrid10c | 988 | 22.1 | 4.0e-8 | 0 |

- Correction to the previous entry: "the hybrid reaches the reference residual on all three scenes" does not
  hold for `wall_break`. Per-step record (scratch diagnostic, not stored): with either stretch step about
  half the steps (124 of 240 with `orth`, 115 with `coupled`) end at the 10-iteration cap above 1e-5, at
  1e-3 to 1e-2 during the collapse; the median falls on one side or the other from run to run (8.5e-7,
  2.7e-5, 3.8e-2, 2.1e-6 in four runs). This is the likely reason for 213–221 broken bonds against
  Newton's 182–189.
- Finisher run to convergence on `wall_break` (same diagnostic; cap 300; total iterations per step in
  blocks of 24 steps): `block_cg` alone 28, 23, 71, 32, 32, 38, 50, 12, 9, 7 (9 steps unconverged, 186
  broken); network 20 + CG 40, 42, 35, 40, 78, 56, 40, 24, 23, 24 (7 unconverged, 175 broken); network
  5 + CG 50, 92, 56, 31, 49, 76, 57, 28, 12, 57 (19 unconverged, 188 broken). After its 20 iterations the
  network is at 1e-2; `block_cg` is at 1e-6 to 1e-2 after its first 20. So on the breaking wall the `glue4`
  network start saves no finisher iterations; any gain would have to come from its lower cost per
  iteration, not measured here.
- Open: the Hessian for the stretch step costs about 12 ms per evaluation at 20 bodies; `glue4` was trained
  with the two-cycle in its training steps, so it is retrained with the fix (run `glue5`, next entry).

## 2026-12-13 · Phase 3 · Body network retrained with the coupled stretch step (run `glue5`)
- Config `configs/phase3_body_gnn.yaml` run `glue5`; outputs `results/2026-12-13_phase3_body_gnn/glue5/`,
  `results/2026-12-12_phase3_stacks/`, `results/2026-12-12_phase3_glue/` (solvers `g5*`). GPU RTX 4000 Ada
  12 GB, dt 1/120, 240 steps, contact stiffness 1e6, seed 0. 100,000 iterations, 0 bad worlds after 20,000.
  The run was interrupted twice: out of memory at 17,000 (fixed by the per-body Hessian without off-diagonal
  blocks, restarted from zero) and a machine reboot at 62,200 (continued from the 60,000 weights with the new
  `--resume`: schedules continue, optimizer state and training worlds start fresh).
- Network alone, 20 iterations (`--eval`; ms/step · median residual · top drift): stack5 224 · 9.2e-6 ·
  0.09 mm; stack20 304 · 1.2e-3 · 4.5 mm (glue4: fell, 651 mm); stack20y 254 · 4.4e-4 · 0.8 mm; wall 241 ·
  6.1e-6; pile50 386 · 1.6e-2, creep 0.20 m/s (worse than glue4 with the coupled step, 0.04); hulls50 326 ·
  4.4e-4. Zero penetration everywhere.
- Gate scenes, hybrid = network 20 + CG finisher cap 10 (ms/step · iterations · median residual):
  stack20 `g5_h10` 462 · 23.2 · 2.7e-7, drift 1.6 mm (Newton 459 · 3.8 · 5.8e-7, 0.58 mm); pile50 `g5_h10`
  464 · 23.7 · 1.7e-7, creep 8.6 mm/s (Newton 804 · 19.1 · 3.6e-8, 4.2 mm/s).
- Glue scenes: wall_hold `g5_h10` 817 · 23.8 · 1.6e-7 (Newton 418 · 6.3); springs `g5_h10` 1042 · 22.1 ·
  3.5e-8 (Newton 339 · 13.5). wall_break: `g5` alone 520 · 20 · 4.5e-1, 154 broken; `g5_h10` 1149 · 29.2 ·
  9.5e-3, 212 broken (cap reached during the collapse, as with glue4); finisher to convergence `g5_h300`
  2028 · 42.8 · 8.0e-7, 175 broken, against `block_cg` alone 2278 · 29.0 · 1.4e-6, 187 broken and Newton
  1592 · 27.3 · 7.7e-7, 189 broken. So the retrain fixes the stack and leaves the breaking wall as it was:
  the network start saves the finisher nothing there, and Newton is the fastest converged solver on it.
- Variant from the review of PR 3 (network history cleared after the finisher, `clear_history: true`, `x`
  solvers): no gain. stack20 532 ms, drift 5.2 mm; pile50 447 ms, creep 3.8 mm/s; wall_break to convergence
  2883 · 55.0 iterations (worse than 42.8). Not adopted; the option stays for the record.
- Open: the network on steps where bonds break (20 iterations end at 1e-1 to 1e-2); cost on the 7-body
  spring rig (about 1 s per step with the network, unexplained); pile creep with the network alone.
- Tests: 75 passed.

## 2026-12-13 · Phase 3 · Fixes from an outside code audit (no runs)
- GPT-6.3 Astra via OpenRouter reviewed the branch (16 findings; 15 held up on checking, 1 false). Fixed now:
  breaking torque is the energy's torque 2 k_rot sin θ, with θ from the polar rotation (it was k_rot ‖E‖_F,
  √2·cos(θ/2) times too small, and nonzero for a pure stretch); broken bonds no longer stay in the solvers'
  coupling pairs; Voronoi fracture no longer fails when two seeds are closer than the gap (0.6% of random
  training worlds); the torque-breaking test now breaks on torque alone; the chunked contact Hessian test
  now starts in contact.
- Effect on logged results: glue bonds now break on torque about 1.4× sooner at small angles, so the
  wall_break broken counts above (and in `results/2026-12-12_phase3_glue/`) used the old torque; not rerun.
  Feedback `angle` is now the polar angle (the same for a pure rotation).
- Left open from the audit: rotation-only world anchors in the network's isolation test, spring `strength`
  dropped by the scene builder, `evaluate` ignoring the config's `stretch`, `--resume` before the first
  eval, `cg_solve` at tol 0, self-pairs, plastic flow at exactly π, spring extension labelled distance.
- Tests: 89 passed.

## 2026-12-13 · Phase 3 · Hard and soft constraints, plasticity
- Config `configs/phase3_hard_soft.yaml`, script `experiments/phase3_hard_soft.py`, outputs
  `results/2026-12-13_phase3_hard_soft/`. GPU RTX 4000 Ada 12 GB, dt 1/120, 240 steps, contact stiffness 1e6,
  Newton (cap 300, rel_tol 1e-6). Scenes: `hard_chain` (6 cubes, 7 bodies with the anchor) and `soft_beam`
  (6-link cantilever with a 0.12 m weight dropped on the tip).
- Hard = stiff penalty, not an exact constraint: k = factor·μ/h², 2 k_rot = factor·J/h² (μ, J reduced mass and
  inertia, factor 1e3). Soft follows the Houdini Bullet Soft parameters: k = μω², c = 2ζμω, and the same with
  J for rotation, so frequency and damping ratio do not depend on mass. Plasticity is our own rule (the
  Houdini docs name the parameters, not the formula): between steps, where the error passes the threshold
  the rest state moves toward the current one by min(1, rate·h)·(error − threshold); stiffness is scaled by
  hardening^min(1, rate·h). To be checked against Houdini in the A/B.
- Results (ms/step · iterations · median residual · max anchor error): chain_hard 1291 · 13.8 · 5.4e-8 ·
  0.020 mm; beam_hard 116 · 3.0 · 9.0e-9 · 0.038 mm; beam_soft 395 · 10.3 · 3.3e-8 · 2.1 mm; beam_plastic
  330 · 8.7 · 1.5e-7 · 6.8 mm. Zero penetration. Beam tip: hard dips 16 mm and holds the weight; soft dips
  225 mm and settles 63 mm low; plastic ends 547 mm low (tilt 37°) and the weight slides off.
- Why the 7-body chain costs 1.3 s per step: cost follows speed, not size (0.2 s per step at the turning
  points, 2.5 to 3 s at the bottom of the swing; worst step 6.3 s, 44 iterations, step lengths 0.07 to 0.5
  for about 30 of them). Newton starts each step from the step-start state and the contact truncation
  allows a few mm per iteration near other bodies, so fast bodies need many truncated iterations. Probable
  fix, not built: start Newton from a truncated move toward the inertial target, as the network solver does.
  Likely the same cause as the slow spring rig.
- Tests: `tests/test_hard_soft.py` (parameters, plasticity, frequency independent of mass, critical damping,
  hard rods keep length within 2e-5 m).

## 2026-12-13 · Phase 3 · Breaking wall rerun with the corrected breaking torque
- Config `configs/phase3_glue.yaml`, scene `wall_break` only (61 bodies, 31,050 tris, 225 bonds), outputs
  `results/2026-12-13_phase3_glue_torque/` (new folder; the old-torque rows stay in
  `results/2026-12-12_phase3_glue/`). Code at `850f064`. GPU RTX 4000 Ada 12 GB, dt 1/120, 240 steps, seed 0.
- New (ms/step · iterations · median residual · broken of 225), old torque in brackets: Newton 2214 · 31.3 ·
  9.0e-7 · 212 (1592 · 27.3 · 189); `block_cg` 4973 · 42.6 · 2.1e-6 · 210 (2278 · 29.0 · 187); `g5` alone
  928 · 20 · 1.6e+0 · 196 (520 · 154); `g5_h10` 2067 · 28.0 · 1.2e-2 · 221 (1149 · 29.2 · 212); `g5_h300`
  3314 · 42.7 · 5.1e-7 · 204 (2028 · 42.8 · 175). First break at step 5 everywhere, zero penetration.
- Reading: the wall now breaks almost completely (about 210 of 225 bonds with the converged solvers, 189
  before), so there are more loose pieces in contact and every solver is slower per step. The ranking is
  unchanged: Newton is the fastest converged solver, the network start saves the finisher nothing, the
  network alone does not converge on this scene. Iterations rose far less than time (Newton 27.3 to 31.3
  for 1.4× the time), so part of the slowdown is cost per iteration, or machine load, which was not checked.
- Not rerun: wall_hold, springs, stacks, pile, hard/soft scenes (no bond breaks in them). The network
  (`glue5`) was trained with the old torque rule; breaking strength is not a network input. Not retrained.
- Tests: 89 passed (full suite, 587 s).

## 2026-12-13 · Phase 3 · Cone twist and slider joints
- Config `configs/phase3_joints.yaml`, script `experiments/phase3_joints.py`, outputs
  `results/2026-12-13_phase3_joints/`. GPU RTX 4000 Ada 12 GB, dt 1/120, 360 steps, contact stiffness 1e6,
  seed 0, Newton (cap 300, rel_tol 1e-6). Scenes: `cone_chain` (8 bars, 96 tris, 8 cone twist joints, the
  first to the world) and `slider_rig` (4 boxes, 48 tris, 4 sliders, one of them body to body).
- One joint energy, `rodeo/constraints/joint.py`: a frame on each body; one-sided penalties on the anchor
  offset in the goal frame (a range per axis), on the swing past an elliptical cone (max up, max out), on
  the twist past a range, plus an optional motor towards a relative rotation ("target current pose" = the
  target follows the pose each step). Cone twist and slider are presets. Limits are hard (factor · μ / h²,
  factor · J / h²) or soft by frequency and damping ratio (`types.joint`). Derivatives by forward-mode
  automatic differentiation of each joint's 24 coordinates; `psd` clamps each joint's eigenvalues.
- Not mapped from Bullet (velocity-level, no energy counterpart): softness, bias factor, relaxation factor,
  CFM, ERP, the motor's max impulse and correction time, a motor target position. How Houdini's goal and
  constrained axes map to anchor attributes is not on the SideFX pages: to settle with the A/B scenes.
- Results (ms/step · iterations · median residual; position error max; angle past the limit max / at the
  end): cone_hard (20° up, 10° out, 5° twist) 4022 · 14.0 · 2.4e-6; 0.36 mm; 0.86° / 0.06°, largest swing
  20.9°. cone_soft (same limits at 30 Hz, damping ratio 0.5) 6192 · 18.5 · 4.4e-6; 0.34 mm; 47° / 18°: at
  that frequency the limit is too weak for the weight of seven bars, so it is a spring, not a stop.
  cone_motor (60° cone, motor 2 Hz, damping ratio 40, following) 4411 · 13.0 · 3.5e-8; 0.79 mm; 0.26° /
  0.02°, the chain sags until the joints reach 60°. sliders 368 · 2.6 · 7.4e-9; 0.035 mm; 0.13° / 0.00°,
  rotation stops at 45.1° of 45°, the 0.6 m rail is used to its end. Zero penetration everywhere.
- Cost: 4 to 6 s per step for 8 bodies. The joint energy itself is 3 ms (value), 14 ms (gradient) and 45 ms
  (Hessian) per call, so it is not the cause; the scene is the swinging chain again (see the hard chain
  entry: Newton from the step-start state under contact truncation); probably worse here because the bars are 1 cm apart, not measured.
- Open: the network has no joint input (joint scenes run with Newton or block descent); joints do not break
  or switch yet; a hard stop is fully inelastic with this integrator (the twist test stops, no bounce).
- Tests: `tests/test_joints.py` (14: measures, gradient and Hessian against finite differences, PSD clamp,
  world and inactive joints, motor, parameters, three dynamics tests). Full suite: 103 passed.

## 2026-12-13 · Phase 3 · Why small fast scenes were slow: the trust ball, not the Newton start
- Config `configs/phase3_newton_start.yaml`, script `experiments/phase3_newton_start.py`, outputs
  `results/2026-12-13_phase3_newton_start/`. GPU RTX 4000 Ada 12 GB, dt 1/120, 240 steps, contact stiffness
  1e6, seed 0, Newton (cap 300, rel_tol 1e-6). Scenes: `chain_hard` (6 bodies, 72 tris), `cone_hard` (8 bodies,
  96 tris, 8 joints), `springs` (7 bodies, 84 tris).
- The earlier diagnosis (hard chain and joints entries: "start Newton from a move toward the inertial target")
  was wrong. Built and measured first (`common.inertial_start`, option `start_passes`): on the first 60 steps
  cone_hard 6546 → 6265 ms/step, chain_hard 2712 → 2691. With stiff constraints the inertial target stretches
  them, raises the energy, and the move is dropped.
- Profile of one chain step at 5 m/s (4.4 to 6.2 s, 21 to 30 iterations): the truncation fraction starts at
  0.09 and climbs for 10 to 15 iterations with nothing in contact. Cause: a truncated move stays inside a
  ball of γ·query_radius/2 = 4.25 mm around the last detection, and a body at 5 m/s travels 41 mm a step.
  The cut steps fail the line search (step lengths down to 0.016): 160 to 200 energy and gradient
  evaluations a step, 75 % of the time.
- Fix: `ContactParams.query_growth` (default 1 = off). At the start of a step the query radius is set from
  the predicted travel (ball = 1.1 × the largest vertex displacement to the inertial target), between the
  base radius and query_growth × it; detection and the trust ball follow. The contact energy does not change
  (pairs beyond the 2 mm contact radius carry none). The same three steps: 0.44 to 1.0 s, 10 to 11 iterations.
- Results, 240 steps (ms/step · iterations; all complete, zero penetration, residuals as before):

  | scene | Newton | + inertial start (8 passes) | + query_growth 10 | both |
  |---|---|---|---|---|
  | chain_hard | 1590 · 13.8 | 1380 · 11.7 | 362 · 6.4 | 400 · 7.1 |
  | cone_hard | 4879 · 15.7 | 3872 · 13.9 | 3102 · 12.2 | 2211 · 10.4 |
  | springs | 913 · 14.7 | 760 · 11.5 | 472 · 7.6 | 533 · 8.4 |

- Same motion? Body positions against plain Newton: chain_hard within 6e-8 m for every variant; springs within
  7e-7 m at 1 s and 0.6 mm at 2 s; cone_hard 0.3 to 1.5 mm at 0.5 s and 9 to 33 mm at 2 s (the chain rests on
  its hard stops; which run is closer to the exact solution was not checked). Joint errors are the same
  (position 0.35 to 0.46 mm, angle past the limit 0.86 to 0.91°).
- Still open: cone_hard costs about 250 ms per iteration for 8 bodies (chain_hard about 57), so most of its
  remaining cost is per iteration, not iteration count. Not profiled yet. `query_growth` is not yet tried on
  dense scenes (wall, pile), where a larger query radius means more candidate pairs; default stays off until
  it is. The baseline timings differ from earlier entries (chain_hard 1291 then, 1590 now): machine load was
  not controlled.
- Tests: `tests/test_line_search.py` (4 for the inertial start), `tests/test_constraints.py` (a thrown box on
  a spring hitting a second box: the same in-plane motion to 1e-6 m with either option, fewer iterations with
  the larger ball). Full suite: 108 passed.

## 2026-12-13 · Phase 3 · Cone chain profile: neighbour collisions and the cost of the joint derivatives
- Same config and output folder as the entry above (`configs/phase3_newton_start.yaml`, new scene `cone_free`;
  `results/2026-12-13_phase3_newton_start/`). GPU RTX 4000 Ada 12 GB, dt 1/120, 240 steps, 8 bodies, 96 tris,
  8 joints, seed 0, Newton (cap 300, rel_tol 1e-6).
- Profile of cone_hard with query_growth 10, steps 45 to 51 (5 to 6 m/s): 10 to 17 s a step, 24 to 38
  iterations, truncation fraction from 0.04. The bars are 1 cm apart, so each is a contact candidate of the
  next (560 vertex–triangle and 1183 edge–edge pairs) and the division planes between them cut every move,
  although the bars move together. 350 to 400 gradient evaluations a step from failed line searches; the
  joint gradient is 15 ms of each 23 ms.
- Fix 1: `AbdProblem(..., no_collide=pairs)` adds those body pairs to the contact filters; config key
  `collide: false` on a joint kind (`fracture.no_collide`). Default: joined bodies collide, as before.
  Step 45: 9.9 s, 24 iterations → 0.48 s, 6 iterations.
- Fix 2: joint derivatives by reverse mode (`grad`, `jacrev(grad)`) instead of forward mode. Same values to
  1e-16; Hessian 41 → 18 ms, gradient 12 → 10 ms per call, flat from 8 to 512 joints (fixed overhead of
  `torch.func`; the CPU is no faster).
- Results, 240 steps (ms/step · iterations · median residual), with fix 2 in all rows:

  | scene | Newton | + query_growth 10 | + inertial start too |
  |---|---|---|---|
  | cone_hard (neighbours collide) | 3689 · 15.9 · 2.5e-6 | 2400 · 12.4 · 3.4e-6 | 1582 · 10.7 · 4.5e-6 |
  | cone_free (`collide: false`) | 2577 · 13.3 · 9.3e-9 | 463 · 6.2 · 1.7e-8 | 484 · 6.5 · 8.7e-9 |

  Against the first cone chain run (4022 to 4879 ms/step): 463 ms, about 10×. The `newton_start` row of
  cone_hard in this folder is from before fix 2.
- The motion is not the same without neighbour collisions: twist max 0.0° instead of 5.0°, position error
  0.05 mm instead of 0.37 mm, swing max 21.1° (20.9°). At the 20° limit the bar corners come within 1.1 mm of
  the next bar, inside the 2 mm contact radius, so in cone_hard the bars push on each other and twist the
  chain. Which one a scene wants is a modelling choice.
- Open: joined bodies that do collide and move fast together are still slow (the truncation is per body
  against absolute motion; a fix would need a truncation relative to the neighbour's motion). Joint Hessian
  18 ms and gradient 10 ms per call remain a fixed cost on small scenes.
- Tests: `tests/test_contact_bridge.py` (filter keys of a no-collide pair). Full suite: 109 passed.

## 2026-12-13 · Phase 3 · Tier 2 joints: the six-axis joint and its presets
- Config `configs/phase3_joints6.yaml`, script `experiments/phase3_joints6.py`, outputs
  `results/2026-12-13_phase3_joints6/`. GPU RTX 4000 Ada 12 GB, dt 1/120, 360 steps, seed 0, Newton (cap 300,
  rel_tol 1e-6, query_growth 10). Scene `joint_gallery`: 7 bodies, 84 tris, 7 joints, all on the world,
  nothing in contact.
- The joint energy of `rodeo/constraints/joint.py` gained a second way to measure rotation, per axis:
  M = R_x R_y R_z (x fixed in the goal body, z in the constrained body, |α_y| < 90°), a range per angle
  (lo = hi locks, ±inf frees), and on each of the six axes of any joint a spring (stiffness, rest value) and
  a damper or velocity motor (c/(2h) · (change − h · target velocity)², a dissipation potential). Presets:
  `ball` (Bullet point to point), `hinge`, `fixed`, `universal`, `hinge2`, `six_dof`; the two Bullet spring
  joints are `six_dof` with axis springs. Parameters: `types.axes` (spring by frequency and damping ratio or
  by stiffness; motor strength factor · m / h).
- Reading of the Bullet joints, from the handoff's plan and not checked line by line in the headers:
  universal = two free angles with the middle one locked; hinge2 = universal plus travel and a spring along
  the first axis and a steering limit. Bullet frees a different pair of its Euler angles for the universal
  joint; here the locked one is always the middle axis.
- Not mapped (velocity-level, no energy counterpart): per-axis ERP, CFM and stop values, bounce at a limit,
  a motor's maximum force (ours has a strength, so its speed sags under load instead of saturating), servo
  motors other than "spring to a rest value". Gear is not built: it couples two angular velocities; a
  dissipation potential on the two step rotations would do it, to be tried next.
- Result: gallery 384 ms/step · 4.2 iterations · residual 2.4e-8, all steps complete; position error at most
  0.010 mm, angle past a limit at most 0.07°, 0.00° at the end.
- Tests, `tests/test_joints6.py` (16): angles of R_x R_y R_z, which axes each preset locks, a universal joint
  between two bodies, spring and motor energies, parameters, gradient and Hessian against finite differences
  on a mixed set (every preset, a cone twist, springs, motors, damping), finiteness at rest; dynamics: a
  hinge spins through full turns as freely as a ball joint and keeps the other angles under 1e-4 rad, a
  hinge limit stops a falling arm at −60°, a velocity motor holds 2 rad/s within 0.1 while lifting a box, a
  ball joint holds its anchor within 0.02 mm, a fixed joint holds a box beside its anchor, a universal joint
  passes no turn about its locked axis, a 2 Hz axis spring has the implicit-Euler period within 1 %, a
  hinge2 wheel spins at 8 rad/s, steers to its ±20° limit and settles at m g / k on its spring.
- Limits of the measure: angles live in (−180°, 180°], so a limit range must not straddle ±180°, and α_y
  must stay inside ±90° (as in Bullet). Implicit Euler slows a free spin (6 rad/s for 2 s turns 9.7 rad, not
  12, with or without a joint).
- Full suite: 125 passed (1959 s).

## 2026-12-13 · Phase 3 · Tier 2: gear
- Config `configs/phase3_joints6.yaml` (scene `gears`), script `experiments/phase3_joints6.py`, outputs
  `results/2026-12-13_phase3_joints6/gears/`. GPU RTX 4000 Ada 12 GB, dt 1/120, 360 steps, seed 0, Newton (cap
  300, rel_tol 1e-6, query_growth 10). Scene `gear_train`: 3 bodies, 36 tris, 3 hinges to the world, 2 gears;
  nothing in contact.
- `rodeo/constraints/gear.py`: Bullet's gear is a velocity condition, ω_a·n_a + ratio·ω_b·n_b = 0. As a step
  energy: φ = the turn of each body over the step about its own axis (the twist of A A₀⁻¹), and
  V = ½ k (e + φ_a + ratio·φ_b)², k = factor · J / h². e is the mismatch left by earlier steps (`hold`,
  default on), so the angles stay in ratio and not only the speeds; `hold: false` is Bullet's velocity gear.
  A gear is its own set next to constraints and joints (`AbdProblem(..., gears=)`); it applies torque only.
- Result: 484 ms/step · 4.0 iterations · residual 1.3e-9, all steps complete. Angle mismatch at most 0.017°
  (while the motor spins the wheels up), 0.0000° at the end; hinges hold within 0.001 mm.
- Tests, `tests/test_gear.py` (5): the measure (turn about the gear axis only, no position, axes carried by
  the bodies), carrying the mismatch, gradient and Hessian against finite differences, and three boxes on
  hinges (driven wheel, 2:1 partner, a third round a corner with ratio −1): angles in ratio within 1e-4 rad
  over 2 s. With a hard gear the velocity version was as accurate in that test (2.5e-5 rad both); the
  difference `hold` makes was not shown by any run.
- Cost: 120 ms per iteration for 3 bodies is the fixed overhead of the automatic derivatives, now paid twice
  (joints and gears).
- Not mapped: nothing of Bullet's gear beyond ERP/CFM. With this, every Tier 2 joint of the handoff list
  has an energy: point to point, hinge, six-axis and its spring variants, fixed, universal, hinge2, gear.
- Gear, full suite at that commit (`6103ce6`): 130 passed (2307 s).

## 2026-12-14 · Phase 3 · Breaking and switching of joints
- Config `configs/phase3_switch.yaml`, script `experiments/phase3_switch.py`, outputs
  `results/2026-12-14_phase3_switch/`. GPU RTX 4000 Ada 12 GB, dt 1/120, 360 steps, contact stiffness 1e6,
  seed 0, Newton (cap 300, rel_tol 1e-6, query_growth 10). Scene `breaking_beam`: the cantilever of the hard
  and soft entry with 3 cm gaps (6 planks and a 6.9 kg box dropped 0.1 m on the end; 7 bodies, 2064 tris),
  6 hard joints, and behind each a cone twist joint (25° up, 5° out, 5° twist, motor following the pose).
- Breaking: `JointSet` and `GearSet` have strengths like `ConstraintSet` (force of the position limits,
  torque of the rotation limits; a joint inside its limits carries no load and cannot break). Checked
  between steps, in `update`.
- Switching, `rodeo/constraints/switch.py`: a successor is built with the scene, switched off, and linked to
  the constraint it waits for (Houdini: `next_constraint_name`, `next_constraint_type`). After the sets'
  updates at the end of a step, `Switches.apply` turns on the successors of what broke and gives them their
  rest shape from that pose (`reset` on each set: a joint's anchor and frame on the goal body become those of
  the constrained body; glue-like anchors move, springs take the current length). Links fire once, chains
  move one link a step, a waiting successor does not count as broken. "Broken" = was active and no longer
  is, so a caller's own rule can break a constraint by clearing `active`.
- Results (ms/step · iterations · median residual; all complete, zero penetration):
  `hold` (no strength) 418 · 2.9 · 8.4e-9, nothing breaks, no joint switches on.
  `bend` (hard joints break at 170 N·m) 558 · 4.9 · 1.1e-7: first break at step 17, when the box lands; 3 of
  6 hard joints break and their cone twist joints take over, bend to 25.0° and hold (0.00° past the limit).
  `snap` (cone twist joints break at 20 N·m, weaker brake) 447 · 3.8 · 3.8e-8: 4 hard joints break, 4 cone
  twist joints switch on, 1 of them breaks at its limit; 3 active at the end.
  Strengths were tuned by hand to get these three behaviours: at 90 N·m the hard joints broke at step 3,
  from the start-up swing of the beam, before the box arrived.
- Not done: Houdini attribute names and the `broken` group on export; switching to or from gears in a scene
  (the mechanism is the same, only tested for breaking); glue half-life and propagation; a break rule on
  impact. The network still has no joint input.
- Tests, `tests/test_switch.py` (7): a joint breaks just above its force or torque strength and not below, a
  gear over its torque; reset of joints (exact for rigid bodies) and of anchors; a successor waits, takes
  over with zero energy at the pose of the break and fires once; a chain glue → cone twist → hinge; and a
  glued box too heavy for its glue that ends hanging at the 40° limit of its cone twist joint.
- Full suite: 137 passed (2450 s).

## 2026-12-14 · Phase 3 · Handoff tests: glass drop and slab under a heavy weight
- Config `configs/phase3_handoff.yaml`, script `experiments/phase3_handoff.py`, outputs
  `results/2026-12-14_phase3_handoff/`. GPU RTX 4000 Ada 12 GB, dt 1/120, 240 steps, contact stiffness 1e6,
  seed 0, Newton (cap 300, rel_tol 1e-6, query growth off). Glue stiffness 2e9 N/m³ in all four scenes.
- Scenes (`rodeo/scenes/fracture.py`): `glued_glass`, a cup 0.24 m across and 0.32 m tall of 4 rings of 10
  wall pieces and 10 base wedges (50 bodies, 3048 tris, 90 glue bonds, 5 mm gaps; not Voronoi: Voronoi cells
  of a box cannot make a hollow shape), tilted 25°, moving down at 3 m/s from 5 cm. `loaded_slab`, a 40-piece
  Voronoi slab 1.2 × 0.1 × 0.5 m (138 kg) across two fixed supports with a 0.25 m box set down on its middle
  from 1 cm (43 bodies, 13440 tris, 109 bonds). The experiment now passes a scene's fixed bodies on.
- Results (ms/step · iterations · median residual; all complete, zero penetration):
  `glass_drop` (strength 2e5 Pa) 427 · 6.1 · 2.2e-8: 22 of 90 bonds break from the step of the impact; the
  base and rim on the struck side come off in pieces, the rest of the wall stays in one piece on its side.
  `glass_hold` (no strength) 133 · 1.6 · 8.1e-7: bounces, ends standing; bonds stretch at most 0.42 mm.
  `slab_break` (4e5 Pa, 125 kg box) 510 · 7.6 · 2.4e-7: first break at step 6, 35 of 109 bonds; the slab
  folds in the middle and the box ends on the floor between the supports, the two ends lean on the supports.
  `slab_hold` (same glue, 12.5 kg box) 123 · 2.1 · 4.0e-8: nothing breaks, bonds stretch at most 0.085 mm.
- Strengths chosen by a scan on 60 steps, not from a material: with the wall's glue (2e8 N/m³, 2e4 Pa)
  every bond of the glass broke at the impact and the slab broke under its own weight (beam estimate of its
  bending stress: 2.4e5 Pa). Glass at 1e6 Pa: 1 bond breaks. Slab at 3e5: 51 break; at 1e6: none under 125 kg.
- "Plausible" is judged by eye from the videos; no reference solver or experiment to compare with. The pieces
  are large and few, so nothing here looks like real glass shattering. Reference solver only, no network.
- Tests, `tests/test_handoff_scenes.py` (3, CPU): pieces closed and convex, glued pieces face each other
  across the gap with the anchor in it, tilt moves pieces and anchors together, supports fixed and under the
  slab. Full suite not rerun for this entry (scene and experiment additions only; last full run 137 passed).

## 2026-12-14 · Phase 3 · Joint and gear inputs for the network, retrain `joint6` (negative result)
- Config `configs/phase3_body_gnn.yaml` run `joint6` (joints: true, joint_worlds 0.25, otherwise as `glue5`);
  100k iterations, 11,213 s, 0 bad worlds; RTX 4000 Ada Laptop 12 GB, dt 1/120. End check, 20 iterations:
  stack5 residual 2.1e-4, stack20 8.5e-3, both complete, zero penetration.
- Evaluation `configs/phase3_joint_net.yaml` → `results/2026-12-14_phase3_joint_net/`, 240 steps, all 42 runs
  complete with zero penetration. Network alone, 20 iterations, median residual / max joint position error,
  `joint6` vs `glue5`: cone_free 1.6 / 0.12 mm vs 3.1 / 0.07 mm; cone_hard 16 / 0.52 vs 4.9 / 0.38;
  sliders 1.1 / 0.54 vs 1.5 / 0.07; gallery 2.0e3 / 4.7 vs 2.7 / 0.10; gears 1.1e3 / 4.4 vs 6.3 / 0.05;
  wall_hold (61 bodies, 225 bonds) 2.8e-2 vs 2.4e-2.
- The joint inputs did not help. On the scenes whose joint kinds were trained (cone, slider) `joint6` is about
  level with `glue5`; on the gallery and gears (motors, axis springs, gears: not in the training worlds) it is
  far worse alone. With the CG finisher (cap 10) both reach Newton's joint errors on sliders, gallery, gears
  (residual 1e-4 for `joint6`, 1e-8 for `glue5`); on the cone chains both stop at 1e-3 to 1e-6.
- Time, ms/step: the network runs are 2 to 4 times slower than Newton on the small scenes except the cone
  chains (1,250 vs 2,280 to 3,190 for Newton at base radius). `newton_ball` (query_growth 10) took 10,201
  on the wall against 331 without: do not use the growth on dense scenes.
- `glue5` stays the network to use. Not tried: gears, motors and axis springs in the training worlds.
- Full suite after the joint-input commits: 145 passed (2,082 s).

## 2026-12-14 · Phase 3 boundary · Report
- `results/2026-12-14_phase3_boundary/summary.md`: table of the three handoff tests, constraint coverage
  against the handoff list, solver comparison, gaps against the publication standard. No new runs.
- Exit "plausible breaks with zero intersections" met with Newton on wall, glass and slab; every Tier 1 and
  Tier 2 constraint has an energy with derivative checks. Network kept: `glue5` (owner decision, 2026-12-14).
- Open against the 2026-12-11 standard: Houdini A/B, several seeds, run-to-run variation; not built: glue
  half-life and propagation, `impact` feedback, animated bodies, Houdini attribute names.
- Stopped here for the owner's decision on closing Phase 3.

## 2026-12-14 · Phase 3 · Glue impact rule (half-life, propagation) and animated bodies
- Config `configs/phase3_finish.yaml`, script `experiments/phase3_finish.py`, outputs
  `results/2026-12-14_phase3_finish/`. GPU RTX 4000 Ada 12 GB, dt 1/120, 240 steps, contact stiffness 1e6,
  seed 0, Newton (cap 300, rel_tol 1e-6), one run each. Wall: 61 bodies, 31,050 tris, 225 bonds.
- Impact rule (`rodeo/constraints/anchor.py`; ours, Houdini documents the parameters without a formula): each
  step every body's contact impulse (h × the summed size of the contact forces on its vertices) is shared
  among its active bonds; a bond's accumulated impact decays by 0.5^(h/half_life), moves by
  `propagation_rate` towards the mean of its neighbours `propagation_iterations` times, and the bond breaks
  over `impact_strength`. Feedback `impact` per constraint. One more contact gradient per step when used.
- Wall, impact strength 150 N·s/m² of bond area (a fifth of the largest impact in an unbreakable probe run,
  11 N·s on a bond), no force strength (ms/step · iterations · residual · broken of 225): half-life 0.02 s
  427 · 7.0 · 9.7e-8 · 63; half-life 0.5 s 1230 · 23.9 · 7.2e-7 · 215; 0.02 s with propagation 0.5 × 3
  389 · 7.0 · 3.0e-8 · 82. First break at step 4 in all, zero penetration. Timed while other jobs used the GPU.
- Animated bodies (`rodeo/constraints/animation.py`): a simulated body pulled to keyed poses by a stiff copy of
  its inertia term (weight w), released after a set number of steps; `AbdProblem(..., animation=)`.
  A released box keeps the animation's velocity within 1e-3 m/s (test); an animated box pushes a free one.
- `ram` (the ball driven through the wall at 2 m/s for 80 steps, then released): with an unlimited pull
  (w = 1e4) the ball jammed at the wall, 1 m behind its keys at the end: the contact force is capped at
  stiffness × radius per contact point and glue breaks only between steps, so the gap closed to zero and the
  truncation held everything. With a hard cap of 1500 N: 18.8 s/step, 175 iterations (60-step probe), and an
  `eigh` failure later in the full run (cause not found). With a smooth cap of 1500 N and w = 10 (as
  configured): 2312 ms/step · 43.3 iterations · 7.2e-7, complete, zero penetration, 199 bonds broken; the
  ball falls at most 81 mm behind its keys at the wall (68 mm at step 24) and is within 1 mm of them at step 32; speed 2.000 m/s
  on its last animated step, 2.002 on the next.
- Differences from Houdini to carry into the A/B: an animated body here has a maximum force (there it is
  unstoppable); impact is fed by resting contact too (m g h a step, settling near m g T / ln 2 for half-life
  T); joints and gears do not break on impact; the network has no input for animated bodies or impact.
- Tests: `tests/test_impact.py` (5), `tests/test_animation.py` (6).
- Full suite with the impact rule and animated bodies (smooth force limit): 156 passed (2,172 s).

## 2026-12-14 · Phase 3 · Seeds and run-to-run variation
- `configs/phase3_variation.yaml`, `experiments/phase3_variation.py` → `results/2026-12-14_phase3_variation/`
  (`summary.md`, `metrics.json`). 55 runs, all complete, zero penetration in every one. Seeds 0 to 4 and 5
  runs of seed 0 per case (stack20: repeats only, it has no seed). RTX 4000 Ada Laptop 12 GB, dt 1/120,
  contact stiffness 1e6; body, triangle and constraint counts per case in `summary.md`. No videos (`--no-video`).
- Same seed run 5 times (mean ± sd; largest body distance from the first run at 2 s):
  wall_break newton 1957 ± 244 ms/step, 209 ± 4 broken (202 to 213), 501 mm ·
  glass_drop newton 309 ± 7, 22 broken every time, 1e-4 mm · slab_break newton 378 ± 11, 35 every time, 3e-5 mm ·
  pile50 newton 681 ± 28, 1.4 mm · pile50 g5_h10 479 ± 27, 174 mm ·
  stack20 newton 421 ± 9, 0.8 mm, top drift 0.49 ± 0.18 mm · stack20 g5_h10 516 ± 29, 5.4 mm, top drift 3.9 ± 1.5 mm.
- Over 5 seeds: wall_break 1975 ± 124 ms/step, 203 ± 11 broken (188 to 213) · slab_break 869 ± 277 ms/step
  (369 to 1218), 44 ± 6 broken (35 to 54) · pile50 newton 711 ± 116 ms/step, 20.3 ± 3.2 iterations ·
  pile50 g5_h10 462 ± 37 ms/step, 23.5 ± 0.3 iterations. glass_drop gives the same result for every seed
  (22 broken, 162.4 mm/s): the seed does not change that scene, so its "5 seeds" column is 5 more repeats.
- Reading: the glass and slab repeat to within rounding; the wall does not (bodies end up to 0.5 m apart
  between identical runs, broken count varies by 11), so single-run wall numbers carry about ± 4 bonds and
  ± 12 % time. Cause of the wall's run-to-run difference not investigated. The hybrid is less repeatable than
  Newton on the same scene (pile 174 mm against 1.4 mm; stack top drift 8 times larger). The hybrid's time
  advantage on pile50 holds over seeds (462 ± 37 against 711 ± 116 ms/step); on stack20 it is slower than Newton.
  Slab seed 0, the one in the boundary report, is the cheapest and least broken of the five seeds.

## 2026-12-14 · Phase 3 · Why the wall does not repeat run to run
- From the 5 repeats in `results/2026-12-14_phase3_variation/wall_break/`: positions already differ at the
  first saved frame by 1e-16 m (rounding), reach 5e-9 to 2e-8 m by step 8 (just after the first breaks at
  step 5), and one repeat breaks a different bond at step 8 (73 against 72 intact); the others first differ
  in bond count at steps 99 to 127. From there the debris diverges (0.5 m at 2 s).
- Source of the rounding difference (probe on the wall's first step, same state evaluated 6 times in one
  process): glue gradient differs by 2.8e-14 of 455 and glue Hessian by 3.7e-9 of 2.8e7 between calls; inertia,
  gravity, orthogonality, contact detection and the energy value are identical. The glue sums per body with
  `index_add_`, which on CUDA adds repeated indices in no fixed order; the same call is used for contact
  forces, joints and the block solver.
- Check: with `torch.use_deterministic_algorithms(True)` (and `CUBLAS_WORKSPACE_CONFIG=:4096:8`), two 60-step
  wall runs are bit-identical (largest difference 0.0 in position and deformation; 174 broken both times); a
  run without it differs from them at the first frame and by 8.7 mm at step 60. No "not deterministic"
  warnings, so nothing else in the Newton path needs it. Cost in that 60-step window (one run each, RTX 4000
  Ada): 2878 and 2957 ms/step against 2256 (about 30 %; 40.4 against 38.2 iterations).
- So: not a bug. Rounding-order noise is amplified by the break threshold and by the collapse, which is
  chaotic. The glass and slab have the same noise (1e-7 mm) and no amplifier. Not yet done: a switch in the
  experiment scripts; the hybrid's larger spread (pile50, stack20) not examined, and deterministic mode
  not tried on the network path.

## 2026-12-14 · Phase 3 · `--deterministic` switch
- `rodeo.solvers.common.set_deterministic`; option `--deterministic` in `experiments/phase3_glue.py` and
  `experiments/phase1_reference.py` (off by default; recorded as `deterministic` in metrics.json).
  `tests/test_deterministic.py` (1 passed).
- Two runs each with the switch, RTX 4000 Ada, dt 1/120: wall_break newton, 30 steps: positions and deformation
  identical (largest difference 0.0). pile50 `g5_h10` (network + finisher), 90 steps: identical (0.0); without
  the switch the repeats of this case were up to 96 mm apart at 0.5 s. So the hybrid's spread has the same cause.
- Not measured: the cost on full-length runs (about 30 % in the wall's first 60 steps, logged above); the other
  experiment scripts do not have the option.

## 2026-12-14 · Phase 4 · Bridge, first slice: a glued wall from Houdini and back
- Owner decisions: PR 4 (Phase 3) merged; the solver stays in WSL and Houdini talks to it through a bridge
  (no PyTorch/Warp in Houdini's Python for now). Branch `phase4-houdini`.
- `configs/phase4_houdini.yaml`, `tools/houdini/rodeo_scene.py` (Houdini side: export, run), `rodeo/io/scene.py`
  (file format, inset, glue mapping), `tools/houdini/solve_scene.py` (solver entry), `tools/houdini/verify_bridge.py`
  → `results/2026-12-14_phase4_bridge/wall/` (metrics.json, bridge.hip, bridge.mp4, scene.npz, rollout.npz).
- Scene built in Houdini 21.0.671: box 1.2 × 0.8 × 0.12 m → Voronoi Fracture (40 pieces) → Assemble (packed);
  Connect Adjacent Pieces (surface points) → 122 glue constraints; a packed ball (radius 0.1 m, 3000 kg/m³) with
  `v` = 6 m/s. 24 fps, 48 frames, 5 steps a frame (dt 1/120), Newton cap 300, contact as in Phase 3, glue 2e8 N/m³
  and 2e4 Pa, inset 2.5 mm, surfaces subdivided to 0.04 m. RTX 4000 Ada Laptop 12 GB, seed 0, one run.
- Result: complete, 41 pieces, 24,760 triangles, 1179 ms/step, 22.3 iterations, residual 2.1e-7, penetration
  0.000 mm, 87 of 122 constraints broken. In Houdini the pieces `rodeo_apply.py` shows match the rollout to
  1.4e-7 m at frames 0, 12, 24, 36, 48. With the ball at rest instead (6 frames): 0 broken.
- Found on the way: Assemble names the packed points and Pack by name the primitives (both now read, in the
  export and in `rodeo_apply.py`); the values of a vertex attribute are not ordered primitive by primitive, which
  scrambled the triangles until the corners were read one by one.
- Open: the penetration metric flags single vertices on these pieces that are not inside anything (reads exactly
  5.000 mm on 1 to 3 vertices in some frames of the still run; the same vertices are 29 to 69 mm outside the
  nearest piece by its face planes). Not fixed. The wall is not pinned (no world constraints in this scene);
  only glue is read; no Bullet run of the same scene yet; no node UI yet (functions and a hython script).
- Tests: `tests/test_scene.py` (4 passed).

## 2026-12-16 · Phase 4 · Penetration metric fixed (false 5 mm readings)
- Cause: `penetration_depths` built its meshes without `support_winding_number=True`; Warp (1.18.0) then silently
  decides inside or outside by a vote of three axis-aligned rays. On the still wall an exact winding number is 0 at
  every flagged vertex; with the flag the metric reads 0 there. Fix in `rodeo/metrics.py`; regression test in
  `tests/test_phase0_tools.py` (fails without the flag, 11 mm).
- Still wall rerun (6 frames, newton, dt 1/120, RTX 4000 Ada Laptop): penetration 0.000 mm (was 5.000), 0 broken.
- Old against new reading on every saved rollout on this machine (651 files, 12,762 frames, every 10th frame):
  6 files differ, all Phase 0 (4 pile blow-ups at 5 iterations, NeDO's `sphere` and `beam-stiffness-ratio`
  examples). No file goes from zero to nonzero, so the zero-penetration results of Phases 1 to 4 stand. The depths
  given for the Phase 0 blow-ups ("metres deep") do not: 0 to 24 mm with the winding number, on surfaces turned
  inside out. Their metrics.json files were not rewritten.
- Found, not fixed: `rodeo.io.scene.inset` folds Voronoi pieces with small faces (it moves vertices without dropping
  a face that shrinks to nothing): 9 of the wall's 40 pieces have flipped triangles, 4 reach past their original
  surface (piece25 by 8.9 mm). Both false readings in the wall runs were against such pieces (22 and 25). The
  solver simulates these shapes, so this comes before the Bullet comparison.
- Found, not fixed: `experiments/phase1_reference.py` passes `effective_fps` its arguments in the wrong order, so
  `effective_fps` in metrics.json is wrong from Phase 1 on (8.5e9 for the wall). ms/step is right.

## 2026-12-17 · `effective_fps` fixed (arguments were swapped)
- `experiments/phase1_reference.py` passed `effective_fps` its two arguments in the wrong order; every script that
  uses its `rollout_metrics` (the Phase 1 to 3 benchmarks, the Houdini bridge) wrote a number in the billions.
  Regression test: `tests/test_reference_metrics.py` (3.6e9 instead of 1 before the fix).
- Old metrics.json files were not rewritten. Their right value is 60 · dt · 1000 / `ms_per_step_mean`, with dt in
  seconds; ms/step was never affected. The effective FPS in the Phase 0 tables comes from other scripts and is right.

## 2026-12-17 · Phase 4 · Folded pieces fixed: the inset rebuilds a piece from its moved faces
- `rodeo.io.scene.inset` moved vertices and kept the triangles, so a face too small to survive the move turned
  inside out. A convex piece is now the intersection of its face planes, each moved inward: such a face is gone.
  A piece that is not convex still moves by its vertices, and is refused with an error when that folds it.
- The Houdini wall (41 pieces, all convex to 0.01 mm; inset 2.5 mm): smallest clearance from the original faces
  2.50 mm on every piece (before: 9 pieces short, 4 of them outside their original surface, piece25 by 8.9 mm);
  nearest neighbours 5.0 mm apart; volumes within 0.1 % of before; 24,818 triangles after subdivision (24,760).
- Reruns, one each, newton, dt 1/120, seed 0, RTX 4000 Ada Laptop → `results/2026-12-17_phase4_inset/`:
  ball at rest (6 frames) 0 broken, 0.000 mm penetration; hit at 6 m/s (48 frames) complete, 87 of 122 broken,
  0.000 mm, 1549 ms/step, 25.4 iterations (2026-12-14: 87 broken, 1179 ms/step, 22.3). One run each cannot say
  whether the time changed. Not played back in Houdini; the rollout format is the same.
- Tests: `tests/test_scene.py` (7 passed; the four inset tests fail on the old code). Not run: the full suite.

## 2026-12-17 · Baseline on the compute machine (55 runs), and that machine has a hardware fault
- `configs/phase3_variation.yaml` at `5b4393e` → `results/2026-12-17_phase3_variation/` (`summary.md`,
  `metrics.json`). RTX 4070 Ti SUPER 16 GB, i9-14900K, dt 1/120; counts, iterations and settings as on 2026-12-14.
  54 of 55 complete at first; wall_break seed 3 stopped in Triton's compiler (`PassManager::run failed`, in NeDO's
  `grid_centers_extent`). The same command then ran through (211 broken) and stands in as `s3_r0`; the failed run
  is kept as `s3_r0_failed`. Zero penetration in all 55.
- ms/step, laptop (2026-12-14) → compute, 5 runs of seed 0: wall_break 1957 → 1484 · glass_drop 309 → 250 ·
  slab_break 378 → 302 · pile50 newton 681 → 545 · pile50 g5_h10 479 → 407 · stack20 newton 421 → 178 ·
  stack20 g5_h10 516 → 400. So 1.2 to 1.3 times faster, except stack20 newton (2.4); not investigated, but the
  laptop's own time for that scene has ranged from 255 (2026-12-11) to 459 ms.
- Same run on both machines, largest body distance at 2 s: glass_drop 0.004 mm, slab_break seed 0 3e-5 mm
  (other seeds up to 0.9 mm), stack20 newton 1.3 mm, pile50 newton 1.4 mm (seed 3: 140 mm); broken counts equal in
  every glass and slab run. wall_break (up to 0.7 m) and the hybrid runs differ, as they do between repeats on
  one machine. No sign of silently wrong results, but the wall and hybrid runs could not show a small one.
- The machine: Windows logs 68 blue screens since 2026-09-14 (4 on 2026-12-14), with varying stop codes; 214
  program crashes since 2026-11-19, mostly memory access errors in unrelated programs; one corrected "internal
  parity error" from a processor core (2026-11-22). This fits the known instability of 13th/14th generation Intel
  desktop processors; bad memory is not ruled out. Microcode is 0x12F. Until it is repaired: rerun a failed job
  once before looking for a bug, and repeat on the laptop any result that matters.
- Full test suite at `d654955` (both fixes of today) on the compute machine: 166 passed, 0 failed, 0 skipped,
  19 min 37 s (laptop before the fixes: 162 passed, 42 min 35 s). A laptop run at the same commit was stopped at
  127 passed, to free the GPU for other work.

## 2026-12-18 · Overnight on both machines: inset cost, deterministic runs across GPUs, 20 seeds
- Laptop full suite at `a033ef0`: 166 passed, 0 failed, 0 skipped, 46 min 55 s. The compute machine ran about 8.6 h of
  GPU work (wall timing, 55 deterministic runs, 80 seed runs) with no crash and no rerun needed.
- The inset fix did not make the Houdini wall slower (`configs/phase4_wall_timing.yaml`, 5 runs per variant,
  alternating, newton, dt 1/120, 48 frames (240 steps) → `results/2026-12-17_phase4_wall_timing_{laptop,compute}/`).
  ms/step mean (median), old `5b4393e` → new `d654955`: laptop 1491 (833) → 1433 (745); compute 1074 (585) → 984
  (475). Iterations 23.6 → 23.1 (laptop), 26.2 → 23.1 (compute); every run hits the 300-iteration cap at least once,
  and those steps set the mean. Broken 96 → 88 (laptop), 95 → 91 (compute), spread 72 to 101; zero penetration in
  all 20. The 1549 ms/step of 2026-12-17 was one run, near the top of the laptop's spread (1277 to 1884).
- `--deterministic` makes repeats bit-identical on each machine: all 55 runs of `configs/phase3_variation.yaml`
  on each (`results/2026-12-17_phase3_deterministic_{laptop,compute}/`) and 2 Houdini wall runs, 0 mm apart.
  Across the two GPUs, every newton rollout is bit-identical too (68 of 68 files, and the 2 wall rollouts);
  every hybrid (g5_h10) rollout differs, from frame 1 (stack20) or frames 7 to 10 (pile50), up to 0.3 m by 2 s
  (`experiments/cross_gpu_compare.py` → `results/2026-12-18_cross_gpu/summary.*.md`). Cause, on fixed inputs: the
  network's `nn.Linear` rounds the last float32 digit differently on the two GPUs at 50 and 61 rows (largest 4.8e-7,
  59 % of elements); the product without bias, tanh, SiLU, the CPU, and 20 rows agree bit for bit.
- So the compute machine's GPU computed the same 68 newton rollouts as the laptop over 3 hours of a night with its
  hardware fault: no sign of silent errors there. Its faults so far are crashes.
- Cost of `--deterministic`, compute machine (no other load), against its baseline of 2026-12-17: wall_break 1484 →
  2276 (+53 %), glass_drop +21 %, slab_break +27 %, pile50 newton +18 %, hybrid +25 %, stack20 newton +85 %,
  hybrid +100 %; Houdini wall about +12 % on both machines. Laptop wall_break +42 %.
- The laptop slowed down from about 02:56 for the rest of the night, with no change in the work: slab_break seed 0
  ran 446 to 453 ms/step for four identical repeats, then 627; pile50 newton seed 0 1455 to 1106 for identical runs
  (compute: 638 to 645). Its later timings in the deterministic set do not compare. Windows logs show only a Defender
  update (02:44) and a scan stopped at once (03:32); power plan Balanced. Not found.
- 20 seeds on the compute machine, not deterministic (`configs/phase3_seeds20.yaml` →
  `results/2026-12-17_phase3_seeds20/`), all 80 complete, zero penetration: the hybrid is faster than newton on the
  pile in 20 of 20 seeds, 423 against 625 ms/step, ratio 0.69 per seed (0.54 to 0.91; bootstrap 95 %: 0.65 to 0.73).
  wall_break broken 202 ± 10 (187 to 219), slab_break 44 ± 13 (25 to 77), slab_break 315 to 1133 ms/step by seed.

## 2026-12-19 · Phase 4 · The solver node: a Houdini asset with Solve, cancel, playback and solving over SSH
- `tools/houdini/build_hda.py` builds the asset (`rodeo::solver::1.0`; built file not in git), `rodeo_node.py` is its
  Solve button; use and parameters in `tools/houdini/README.md`. It solves in WSL here or on another computer.
- `tools/houdini/verify_node.py`, Houdini 21.0.792 here, solver on the compute machine (RTX 4070 Ti SUPER), the wall of
  2026-12-14 (41 pieces, 122 glue), newton, dt 1/120, seed 0, 6 frames → `results/2026-12-19_phase4_node/`: 9 of 9
  checks. Shown pieces match the rollout to 1.4e-7 m; solving again to the same file shows the new result; a cancelled
  solve keeps its frames and leaves no solver running. Its ms/step are not timings: the test suite shared the GPU.
- Fixed on the way: `rodeo_apply.py` kept showing the old result after a second solve to the same file; `--set` read
  1e-06 as text; constraints other than glue were dropped silently (still not solved, now reported).
- Solving in WSL here: start, error report and cancel checked; no full solve through it since the change (laptop GPU kept
  free). The node has not been looked at in Houdini's interface, only used from hython.
- Full test suite at `54866dd` on the compute machine, in five parts side by side: 167 passed, 0 failed, 0 skipped, 11 min 30 s.
- Open in Phase 4: the other constraint types in the bridge, the A/B against Bullet, the production shot.

## 2026-12-19 · Phase 4 · The glued wall in RODEO and in Houdini's Bullet solver
- `configs/phase4_bullet_ab.yaml`, `experiments/phase4_bullet_ab.py`, `tools/houdini/solve_bullet.py` →
  `results/2026-12-19_phase4_bullet_ab/` (summary.md, broken.png, two side-by-side videos at half speed). Same pieces, ball,
  glue network, friction and gravity as on 2026-12-14; 48 frames at 24 fps; compute machine (RTX 4070 Ti SUPER, i9-14900K);
  one run each. RODEO: newton, dt 1/120, seed 0, 6 strengths. Bullet (Houdini 21.0.559): 12 strengths, in two setups,
  `default` and `fine` (5 global substeps, 50 iterations, 2.5 mm padding instead of 20). All measured on the pieces as Houdini shows them.
- Speed: Bullet 0.4 to 0.9 s for the shot (`fine`: about 2 to 3 s); RODEO about 236 s (984 ms/step, 2026-12-18, run alone).
  About 300 and 100 times slower. (This set's RODEO runs shared the GPU: no timings.)
- Overlap: RODEO 0.000 mm on the shrunk pieces it solves, but 5.0 to 6.7 mm on the pieces shown: each is shrunk by 2.5 mm, so two
  can overlap by about twice that. Bullet default 6 to 31 mm between pieces and up to 69 mm into the ground; `fine` 0 to 4.5 mm and up to
  8 mm. So on this scene a tuned Bullet looks as clean as RODEO. Bullet's numbers checked against Houdini's unpacked points (2e-7 m, two runs).
- Glue: in RODEO more strength broke fewer bonds at every step, by the hit (119, 59, 29, 12, 0, 0 for 5, 20, 40, 80, 160, 320 kPa) and in the end
  (122, 90, 29, 12, 0, 0). In Bullet it did not: in the end 122, 106, 121, 122 at 10, 20, 30, 50 (default). Matched on the hit, 20 kPa is
  about 50 in Bullet's units and 80 kPa about 70 to 100, for this scene and dt only.
- The largest difference: from 40 kPa up RODEO's toppled wall lands without breaking; the Bullet walls matched to it shatter on landing
  (107 to 122 broken). Not explained. One candidate: our glue breaks on stretch only here; the separate impact strength is off in the bridge.
- `solve_scene.py` now also reports the bonds broken per frame. A first Bullet sweep broke nothing: with the glue's Default Operation at
  Set Never the strength never reached the solver.

## 2026-12-19 · Phase 4 · Three hard contact scenes in RODEO and in Houdini's Bullet solver
- `configs/phase4_hard_contacts.yaml`, `experiments/phase4_hard_contacts.py` → `results/2026-12-19_phase4_hard_contacts/` (summary.md, three
  videos). No glue, no inset: what is solved is what is shown. stack: 20 cubes of 0.1 m; rubble: 40 convex pieces under a 585 kg block;
  chain: 9 rings, the top one held, the last 100 times as dense and pushed at 1 m/s. RTX 4070 Ti SUPER, i9-14900K, Houdini 21.0.559, one run each.
  RODEO: newton, dt 1/120, seed 0. Bullet: `default`, `fine` (5 substeps, 50 iterations, 2.5 mm padding), `best` (20, 200, 1 mm), plus per scene below.
- stack: RODEO stands (top drifts 2.3 mm), 82 s. Bullet default falls; fine and best stand (1.8 and 0.4 mm, overlap under 0.1 mm), 1.8 and 10.8 s.
- rubble: RODEO no overlap, nothing thrown over 1 m, fastest piece 1.5 m/s, 133 s. Bullet default and fine let the block down to the ground.
  At 20, 40, 80 substeps: block 36, 43, 48 mm up, 3, 1, 9 pieces thrown, fastest 8.6, 5.9, 29.4 m/s, overlap up to 1.6 mm, 17 to 51 s.
  RODEO's height is not settled either: 47 mm, and 41 mm at dt 1/240. Height favours neither; the calm rubble does hold at both steps.
- chain: RODEO holds, no overlap, 2227 s (Bullet jobs ran beside it). Bullet opens links with convex hulls (they fill the holes) and with concave
  rings even at `best`; with each ring cut into 24 convex segments it holds, overlap up to 0.9 mm (fine, 7 s) and 0.5 mm (best, 33 s).
- Weak spot, convergence: the chain's median relative residual is 5.6e-6 against a target of 1e-6, so at least half its steps did not converge
  (156 iterations/step, 6.2 s/step). Rubble at dt 1/240: 65 iterations/step, 7.2 s/step, against 9.7 and 0.37 s at 1/120 (some measuring
  and tests ran beside it). A smaller step made it much slower. Cause not looked into.
- Reading: Bullet set up with care handles the stack and the chain 8 to 70 times faster. RODEO has zero overlap in all three with one set of solver
  settings and the calmest rubble. No clear win overall; speed and convergence come before a production shot.
- `solve_bullet.py` takes point attributes and proxy collision shapes per setup, and scenes without constraints; the glued wall
  at strength 50 (default) still breaks the same bonds at every frame.

## 2026-12-20 · Phase 4 · Why Newton stalled on the chain and the loaded rubble (diagnosis; full runs still going)
- `experiments/phase4_stall_debug.py`: `capture` restarts a run at a stored frame and saves each step's start state, `replay`
  solves saved steps again with one thing changed, `gaps` lists the smallest gaps per frame. Steps from the runs of
  2026-12-19; RTX 4070 Ti SUPER, newton (cap 300, rel_tol 1e-6). The captured steps are not in git (`results/stall_steps/`).
- Chain, three causes tried on its worst steps. Friction off: 24 and 46 iterations instead of 300. Edge–edge mollifier 0 or 0.1:
  no real help. So friction: the exact Hessian of a sliding contact is zero along the slip, and Newton asked for moves of
  10 to 50 mm. And the line search took any step that lowered the residual, also when it raised the energy.
- Iterations on steps 20, 22 (from frame 30) and 5, 6 (from the start): before 300, 300, 232, 193; energy decides 10, 11, 30, 32;
  secant friction stiffness 6, 8, 10, 9; both 6, 8, 10, 9. (A first "energy" variant accepted every step by mistake; discarded.)
- Rubble at dt 1/240: the contact force ceiling again (stiffness · radius = 2000 N a point; the block weighs 5.7 kN). The most
  loaded pair went 1216 N, 1865 N, 1996 N at frames 8, 44, 52; its gap closed to 0.0018 mm, the truncation then allowed no
  move, and zero-length steps were accepted up to the cap. So the 41 mm block height of 2026-12-19 at dt 1/240 is from a
  locked run and says nothing about the time step. The dt 1/120 run was heading there (1868 N at its last frame).
- Changes: `secant_friction` in the Newton Hessian; the residual decides only where the energy is flat to 1e-9 (`strict`); a step
  that moves nothing ends the solve; `contact_ceiling` in the Houdini bridge raises the stiffness with the weight of the scene;
  metrics report `steps_not_converged`. Block descent and the hybrid get the `strict` rule too, not yet measured there.
- Tests for each; 39 passed in the four files they touch, before the same switches were added to block descent. Full suite not run yet.
- Going: `configs/phase4_newton_stall.yaml`, `phase4_newton_wall.yaml`, `phase4_newton_regress.yaml`. Then: `phase4_hybrid_finisher.yaml` and
  the 20 seeds of `phase3_seeds20.yaml`, since a faster Newton may undo the hybrid's lead on the pile.
- First full runs (one each; stack timed beside another job): rubble dt 1/120 308 ms/step, 11.9 iterations, 1 of 360 steps not
  converged (before: 369, 9.7); rubble dt 1/240 406 ms/step, 16.5 iterations, 5 of 720 not converged (before: 7190, 65.2).
  Contact stiffness is raised in both, so this is not the Newton change alone. The steps still left over are not looked into.

## 2026-12-20 · Phase 4 · Newton before and after the change: hard scenes, benchmark scenes, breaking wall
- `configs/phase4_newton_stall.yaml`, `phase4_newton_regress.yaml`, `phase4_newton_wall.yaml` → `results/2026-12-20_phase4_newton_{stall,regress,wall}/`.
  RTX 4070 Ti SUPER, dt 1/120 unless said, cap 300, rel_tol 1e-6, one run each (wall: seeds 0 to 2). Zero penetration in every run.
- Hard scenes (solve s · iterations · steps not converged; before = 2026-12-19, which did not count those steps):
  chain 2227 (Bullet jobs beside it) · 156 · at least half → 79 · 9.2 · 0 of 360; secant friction alone 79 · 9.2 · 0, strict rule alone 138 · 13.2 · 0.
  Stack 82 → 90 · 4.2 · 0 of 480. Rubble 133 · 9.7 → 111 · 11.9 · 1 of 360; dt 1/240 5177 · 65 → 292 · 16.5 · 5 of 720;
  dt 1/480 (new) 448 · 12.6 · 13 of 1440.
- Rubble with the contact stiffness left at 1e6: 266 s · 20.3 · 53 of 360 at dt 1/120, 256 s · 13.7 · 6 of 720 at 1/240. So at 1/240 the
  Newton change does the work; at 1/120 the stiffer contact is needed as well.
- Rubble block height at dt 1/120, 1/240, 1/480: 48, 42, 50 mm (1e6: 50, 40). No trend, so not evidence of accuracy in either direction.
- Benchmark scenes, before → after (ms/step · iterations · steps not converged of 240): drop 20 · 1.2 · 0 → 40 · 3.0 · 1;
  hulls50 492 · 16.6 · 1 → 706 · 27.6 · 0; pile50 570 · 19.0 · 6 → 595 · 24.6 · 1; stack20 200 · 3.8 · 0 → 220 · 4.5 · 0;
  stack20y, stack5 and wall the same iterations to 0.02, 0 not converged. Creep and top drift unchanged (pile creep 4.2 → 3.8 mm/s).
- Breaking wall, seeds 0, 1, 2: not converged 3, 10, 7 → 1, 0, 1 of 240; iterations 29.6, 38.9, 32.5 → 49.2, 47.5, 43.4; ms/step
  1309, 1670, 1300 → 1538, 1417, 1304; broken 215, 189, 195 → 208, 191, 192. Median residual 1e-6 → 6e-6 although more steps count as
  converged (the tolerance is relative to each step's own start); not looked into.
- Reading: more robust, not faster everywhere. The change removes most unsolved steps, at 30 to 67 % more iterations on the piles and 22 to 66 %
  on the breaking wall. Regression: the single falling box now has one step that runs to the cap. Which of the two switches costs the
  iterations is not separated on these scenes.
- Not done: the cause of the extra iterations and of the steps left over, the hybrid check, the 20 seeds, the full test suite with this change.

## 2026-12-20 · Phase 4 · The extra Newton iterations came from the secant friction stiffness; Newton now switches between the two
- Full suite at `e3b5955`: 169 passed, 2 failed. `test_effective_fps…`: its fake result lacked the new `unconverged` field (test fixed).
  `test_newton_inertial_start…`: one step of a box hitting a box used all 100 iterations. Cause: near the solution the secant stiffness
  makes a sliding contact converge linearly, 0.87 per iteration. The exact Hessian took 25 iterations there, but overshot first.
- Change: `secant_friction="auto"`, now Newton's default: start with the secant stiffness, change to the other Hessian after every iteration that did not
  halve the residual (19 iterations there). A version that changed only after uncut steps was slower on every scene but the stack; dropped.
- `configs/phase4_newton_friction{,_wall,_hard}.yaml` → `results/2026-12-20_phase4_newton_friction/`. RTX 4070 Ti SUPER, dt 1/120 unless said,
  cap 300, rel_tol 1e-6, `strict` on in all, one run each (wall: seeds 0 to 2). Exact / secant / auto, ms/step · iterations · steps not converged:
  drop 20 · 1.2 · 0 / 39 · 3.0 · 1 / 20 · 1.3 · 0; stack20 213 · 3.9 · 0 / 232 · 4.5 · 0 / 257 · 5.3 · 1;
  pile50 280 · 10.6 · 0 / 588 · 24.6 · 1 / 305 · 11.6 · 0; hulls50 431 · 15.8 · 0 / 701 · 27.6 · 0 / 446 · 17.1 · 0;
  breaking wall, mean 742 · 21.0 · 3 / 1454 · 47.7 · 2 / 597 · 18.3 · 3 (of 720); broken 211, 190, 193 / 208, 191, 192 / 204, 192, 192.
- Hard scenes, solve s · iterations · steps not converged: chain 135 · 13.0 · 0 / 79 · 9.2 · 0 / 83 · 9.6 · 0; rubble 75 · 7.7 · 1 / 104 · 10.5 · 2 /
  80 · 8.6 · 1; rubble dt 1/240 94 · 4.9 · 2 / 186 · 9.8 · 3 / 140 · 7.6 · 2. Stack (auto only) 88 · 4.2 · 0. Zero penetration in every run.
- Reading: auto gets back nearly all that the secant stiffness cost and keeps its gain on the chain. It is not the fastest everywhere: exact is 3 to 8 % faster
  on the piles and the rubble, 17 % on stack20 and a third on the rubble at dt 1/240; auto is 20 % faster on the wall and 38 % on the chain.
- Weak spot: step 4 of stack20 was left unconverged in 3 of 7 fresh runs with auto and in none of 5 with exact. From one shared start with noise of 1e-9 m and
  1e-7 m/s the two agree to one iteration on all 24 common starts (auto 63 to 167 iterations, none of 32 unconverged), and the slow tail is there with
  either Hessian, so friction is not its cause. Not explained; one candidate is the curvature that the normal contact Hessian leaves out.
- Correction to the two entries above: their runs used a `newton.py` without its last lines, which count a step as converged when it reaches the
  tolerance on its last iteration or just before nothing moves. Motion and timings are not affected (by reading); their "not converged" counts
  may be slightly too high. The runs of this entry have the lines.
- `phase4_stall_debug.py`: `--variant` was broken by the `strict` argument; replaced by `--true-hessian`, the rest goes through `--set`.
- Full suite with this change, on the same machine in five parts: 171 passed, 0 failed. Open: the hybrid check and the 20 seeds against this Newton.

## 2026-12-20 · Phase 4 · 20 seeds and the hybrid against the corrected Newton: at 50 pieces the hybrid no longer pays
- Hybrid check: `configs/phase4_hybrid_finisher.yaml` → `results/2026-12-20_phase4_hybrid_finisher/`, RTX 4070 Ti SUPER, dt 1/120, 240 steps, seed 0, one run each.
  20 network iterations, then up to 10 of the classical finisher. ms/step, hybrid (its best setting, today's default) / Newton: stack20 326 / 160, pile50 408 / 293,
  hulls50 461 / 451. Steps not converged, hybrid / Newton: 5 / 0, 23 / 0, 43 / 0 of 240. Zero penetration.
- 20 seeds: `configs/phase3_seeds20.yaml` → `results/2026-12-20_phase4_seeds20/`, same machine and config as 2026-12-17 (`2026-12-17_phase3_seeds20`). Before → after,
  mean ± sd over seeds, ms/step: pile50 Newton 625 ± 85 → 295 ± 20; pile50 hybrid 423 ± 30 → 441 ± 19; breaking wall (Newton) 1490 ± 222 → 577 ± 43;
  breaking slab (Newton) 807 ± 240 → 338 ± 36. All 80 runs complete, zero penetration. Bonds broken: wall 202 ± 10 → 204 ± 9, slab 44 ± 13 → 42 ± 12.
- Hybrid time over Newton time, seed by seed on pile50: 0.69 ± 0.10 (0.54 to 0.91, hybrid faster in 20 of 20) → 1.50 ± 0.10 (1.28 to 1.73, in 0 of 20).
  Steps not converged: Newton 0, hybrid 431 of 4800. Wall 12 and slab 65 of 4800. The earlier seeds did not record this count.
- Reading: the hybrid did not get worse, Newton got 2.1 times faster. The hybrid's case from Phase 2 and 3 was made against a Newton that was slow for
  reasons of its own. In these runs (240 steps, 20 and 50 bodies) Newton is at least as fast and leaves fewer steps unfinished.
  Not in every run: in the first second alone of hulls50 (fall and landing, 120 steps, `configs/phase4_scaling.yaml`) the hybrid took 524 ms/step and Newton 667,
  with 41 and 0 of 120 steps not converged.
- Open: whether this holds for more bodies, where the cost of Newton's dense factorisation grows fastest (`configs/phase4_scaling.yaml`, 50 to 1000 pieces, running).

## 2026-12-20 · Phase 4 · 50 to 1000 pieces: the classical solver without the dense factorisation scales, the network still does not pay
- `configs/phase4_scaling.yaml` → `results/2026-12-20_phase4_scaling/`. Random convex hulls dropped in a pile (50 / 200 / 500 / 1000 bodies,
  2,490 / 10,104 / 25,482 / 51,242 triangles), seed 0, dt 1/120, 120 steps (fall and landing), RTX 4070 Ti SUPER, one run each, one job on the GPU.
  `newton` (dense Cholesky), `newton_cg` (the same Newton system by preconditioned conjugate gradients, no dense matrix), `hybrid` (20 network
  iterations, then at most 10 of the CG finisher), `hybrid_full` (the same with Newton's cap of 300). Zero penetration in every run.
- ms/step (steps not converged of 120): 50: newton 667 (0), newton_cg 695 (0), hybrid 524 (41). 200: 1324 (0), 1221 (0), 720 (99), hybrid_full 1597 (0).
  500: 7804 (0), 1858 (0), 804 (112), hybrid_full 2635 (0). 1000: newton did not finish one rollout in the 2 h limit; newton_cg 2650 (0),
  hybrid 834 (111), hybrid_full 2952 (0).
- Traces from identical Newton states (60 iterations): in the landing (steps 20 and 40) at 200 and 500 bodies the hybrid reached 1e-3 of the start
  residual in 0.6 to 1.6 s where Newton and newton_cg did not within 60 iterations; from step 60 on newton_cg was first.
- Reading: the dense factorisation is what fails at size (7.8 s/step at 500, 4.2 times newton_cg). Without it the classical solver grows 1.4 times from
  500 to 1000 bodies. The capped hybrid is fast only by leaving most steps unsolved; required to solve every step it is slower than newton_cg at every
  size (1.31, 1.42, 1.11 times). Its lead in the landing traces does not carry over to whole rollouts.
- Caveats: one scene type and seed, 1 s only, piles of loose pieces without glue.

## 2026-12-20 · Phase 4 · Production shot: a concrete tube rolling into a post (Houdini, convex decomposition)
- From `RBD_concrete_tube_v001.hip` (NAS), rebuilt with a 9 m ramp: 40 tube pieces (1.2 m, 864 kg), 114 glue bonds, 8 m/s down a 30° slope into
  an off-centre post. Solver shapes from Houdini's Convex Decomposition (max concavity 0.05: 52 parts; the bridge's shrink step folded 34 of 42 pieces
  as they were). Bridge changes in `ae9858f`. `configs/phase4_tube.yaml`, outputs in `results/2026-12-20_phase4_tube/` (not tracked).
- Default glue (20 kPa) cannot hold: the spin alone loads it with density · speed² = 154 kPa; 106 bonds broke in the first frame.
- Glue 300 / 1000 / 3000 kPa (stiffness 1e4 times the strength), 30 frames, max_edge 0.10, query_growth 8: broken 109 / 27 / 3 of 114,
  2 of 150 steps not converged in each, 3.5 / 2.5 / 2.5 s per step, zero penetration. 300 kPa shatters on the post as expected.
- Solver failure found: with query_growth 1, at 1000 kPa, step 7 (first touch of the slope) stalled after 8 iterations when one piece's truncation
  fraction reached 0; the group fallback then held every glued piece, the unfinished state was accepted, the tube lost 8 → 1.2 m/s and 38 bonds broke.
  query_growth 8 avoids it in that step; the acceptance of a stalled step is not fixed. query_growth also doubled the time per step.
- Open: at 1000 and 3000 kPa the tube stops dead within one frame at the post (spin 11 → 0 rad/s, no rebound, no swing past the post). Possibly
  contacts pressed flat under the impact; to compare with Bullet on the same scene. Each iteration moves the glued tube only a few mm (gaps of 5 mm between
  its pieces), which is why it needs 15 to 40 iterations per step.

## 2026-12-20 · Phase 4 · Newton by conjugate gradients against dense Newton on every checked scene; a stalled step is now solved again
- Owner decision: RODEO is presented as a classical solver, the network as a negative result; Newton (dense) stays the node's default and
  conjugate gradients become a node option for large scenes. `cg` = `{kind: block, inner: cg, cg_iters: 100, cg_tol: 1e-2, max_iters: 300,
  rel_tol: 1e-6, secant_friction: auto}` (the automatic friction switch is new to it). `configs/phase4_classical_default{,_wall,_hard}.yaml`,
  `configs/phase4_tube.yaml` → `results/2026-12-20_phase4_classical_default/`. RTX 4070 Ti SUPER, seed 0 (wall seeds 0 to 2), one job on the GPU.
- ms/step newton / cg, same result in every row (penetration 0 everywhere): drop 20.5 / 19.9; stack20 225 / 297; pile50 288 / 297;
  hulls50 434 / 458; breaking wall 676 / 959, 592 / 947, 588 / 962 (broken 209 / 208, 191 / 189, 192 / 192); hard scenes stack 186 / 247,
  rubble 238 / 301 (2 and 2 steps not converged), chain 242 / 336. At these sizes Newton is 1.0 to 1.6 times faster.
- Tube, 300 kPa glue, query_growth 8: newton 3539 ms/step, 109 of 114 broken, all at the post (frame 9). cg as first run: 92 broken, 82 of
  them in frame 4 on the slope. Replay: in step 15 the first update lowered the energy and raised the residual 115 → 505 (inner solve only to
  1e-2); three iterations later nothing could move, the step ended "stalled" above its start residual, and the state was accepted. With
  cg_tol 1e-4 (400 iterations) or 1e-6 the same step converges in about 40 iterations at 8.1 m/s, as Newton.
- Change: `block_descent.solve_step(retries=1)`: a cg step that stalls or truncates is solved again from its start (contacts detected again
  there), cg_tol / 100 and cg_iters × 4. Tube with it: 4229 ms/step, 108 broken, at the post in frame 9, 2 of 150 not converged. Hard scenes
  with it unchanged (247 / 301 / 336 ms/step; `hard_retry/`); the other scenes had no stalled cg step, so it cannot change them.
- Not changed: Newton accepts a stalled step as before (the freeze at query_growth 1 in the entry above); counted in steps_not_converged.

## 2026-12-21 · Phase 4 · The tube's dead stop at the post was a solver failure; glued pieces no longer collide with each other
- Bullet first (`configs/phase4_tube_post.yaml`, `experiments/phase4_tube_post.py` → `results/2026-12-21_phase4_tube_post/`; laptop CPU,
  Houdini 21.0.671, glue that never breaks, the pieces as Houdini's convex parts): the tube does not stop at the post. Default setup 0.7 s,
  best 4.7 s for 30 frames; after the hit 3.7 / 3.9 m/s and 10 to 11 rad/s, then it speeds up again; travel 3.85 / 5.78 m.
- RODEO (newton, 3000 and 1000 kPa, rollouts of 2026-12-20): 7.4 → 4.5 → 0.0 m/s at frames 8 to 10, spin 11.5 → 0.1, at rest after; travel 2.97 m.
- Replay (`experiments/phase4_tube_replay.py`, logs in `debug/`, not tracked; RTX 4070 Ti SUPER): steps 0 to 42 converge at about 8 m/s in 36 to 53
  iterations each; step 43 (touching the post) stalls after 23 with the residual 130 → 380 and is accepted at 0.86 m/s; step 44 stalls
  after 2 at 0.01 m/s. Not the step size: at 240 steps a second the same happens (step 51). The blocked piece's truncation fraction falls to
  0 over iterations 9 to 23, from NeDO's division planes, not from the ground rule (`experiments/phase4_tube_stall_debug.py`).
- Two causes. (1) Glued neighbours were contact pairs: a division plane between two pieces 5 mm apart lets each move only about
  γ·gap/2 towards the other per iteration, though both move together, so the tube crawled ~2 mm an iteration (the 15 to 40 iterations a
  step noted on 2026-12-20). (2) At the post the contact is pressed flat: a blocked vertex sits 0.087 mm from the post's face (contact
  radius 2 mm). The contact force has a ceiling, stiffness · radius, set by `contact_ceiling: 2` to 2 × the tube's weight; stopping 8 m/s in
  one 1/120 s step needs about v / (g·dt) ≈ 100 ×. With the gap shut no move towards the post is allowed, and the group fallback then holds
  every glued piece.
- Change: `AbdParams.glued_gap` / `AbdProblem.held_pairs`: two bodies held by a zero-length bond that breaks before it stretches,
  compresses or turns (bond angle × piece radius) by more than glued_gap, with no plastic flow, are left out of contact detection while it
  holds; unbreakable, plastic or spring bonds keep their pair. Off by default; `solve_scene.py` sets it to 2 × inset − radius (3 mm) with
  `glued_contact: false`. `tests/test_glued_contact.py` (3 tests); with test_block_cg, test_line_search, test_constraints and test_impact,
  40 passed on the compute machine.
- Tube, 30 frames, compute machine, one run each, zero penetration in all:
  | run | ms/step | iterations | not converged | broken |
  |---|---|---|---|---|
  | 3 MPa, every pair (2026-12-20) | 2467 | 14.8 | 2 | 3 |
  | 3 MPa, glued pairs skipped | 465 | 8.0 | 2 | 0 |
  | 3 MPa, glued pairs skipped, contact_ceiling 100 | 931 | 15.4 | 0 | 39 |
  | 30 MPa, glued pairs skipped, contact_ceiling 100 | 591 | 10.1 | 0 | 0 |
  With glued pairs skipped the motion is the same to the printed digit until the post (speeds 8.05, 8.09, 8.14 … in the replay) and the dead
  stop stays; with contact_ceiling 100 as well it is gone. 30 MPa (bonds break at 1 mm, still held) matches Bullet's glue that never breaks:
  after the hit 4.7 → 3.2 → 2.3 → 3.4 m/s, travel 4.90 m (Bullet 3.85 default, 5.78 best), spin 6 to 7 rad/s against Bullet's 10 to 11.
  At 3 MPa the impact breaks 39 bonds and the pieces scatter up to 3.4 m.
- Not explained: with every pair checked, contact_ceiling 20 froze the tube on the slope (step 22, a piece blocked by its pairs with the
  slope, a 12-triangle slab with edges up to 9.3 m); with glued pairs skipped at 20 it froze at step 16. 2 and 100 do not. Still open as
  well: Newton accepts a stalled step (now counted, and not seen in the runs at 100).
- Spin on the slope: RODEO 12 rad/s, Bullet 13 to 14. The tube is about 1.3 m across, so rolling at 8.6 m/s is 12.5 to 14 rad/s: neither
  clearly slips. After the post RODEO spins 6 to 7 rad/s, Bullet 10 to 11: not looked into.
- Same check on the glued wall from Houdini (`results/2026-12-14_phase4_bridge/wall/scene.npz`, `configs/phase4_houdini.yaml`, 48 frames,
  compute machine, two runs each, alternating → `results/2026-12-21_phase4_glued_contact/wall/`, not tracked): every pair 637 / 607 ms/step,
  16.2 / 15.4 iterations; glued pairs skipped 641 / 630, 15.4 / 15.5; all four 79 broken, 1 of 240 not converged, zero penetration. All 122
  bonds count as holding, so the change was active: the wall stands still until the ball hits, and nothing gained or lost. Hence
  `glued_contact: false` is now the default in `configs/phase4_houdini.yaml` and the node (*Glued Pieces Collide*, off), and the node
  has *Contact Strength* (`contact_ceiling`, default 2 as before). HDA rebuilt with hython 21.0.671; its settings checked in hython.

## 2026-12-21 · Phase 4 · Piles of 200 and 1000 convex hulls in RODEO and in Houdini's Bullet solver
- `configs/phase4_large_piles.yaml`, `experiments/phase4_hard_contacts.py` (a `pile` scene kind) → `results/2026-12-21_phase4_large_piles/`
  (summary.md, side-by-side videos, not tracked). Random hulls dropped in layers (4 and 8), 48 frames at 24 fps, seed 0. RODEO on the
  RTX 4070 Ti SUPER (compute machine); Bullet on the laptop CPU (Houdini 21.0.671, 16 threads), not the i9-14900K of 2026-12-19.
- 200 pieces: Newton 199 s (830 ms/step, 23.6 iterations), cg 167 s (695 ms/step, 22.8); 0 of 240 steps unconverged, 0.00 mm overlap
  and nothing below the ground in both. Bullet default / fine / best 2.0 / 7.0 / 44 s, overlap at most 17 / 3.6 / 1.4 mm, up to 24 / 4.2 /
  1.9 mm below the ground.
- 1000 pieces (cg only; dense Newton did not finish 1000 in 2 h on 2026-12-20): 305 s (1272 ms/step, 36.3 iterations), 0 unconverged,
  0.00 mm overlap. Bullet 5.4 / 35 / 190 s, overlap at most 21 / 5.3 / 2.5 mm, 31 / 5.3 / 2.1 mm below the ground; best throws 3 pieces
  over 1 m and its fastest piece still moves at 3.7 m/s in the last 0.5 s (RODEO 0.27).
- Reading: RODEO's results hold at 1000 pieces (no overlap, nothing thrown). Its time is 1.6 times Bullet's best setup at 1000 pieces
  (3.8 times at 200) and 57 times Bullet's default (84 times at 200), on different processors. At 200 pieces cg was already faster than
  dense Newton.
- The first cg run at 1000 stopped in frame 38: `torch.linalg.eigh` (cuSOLVER, batched) failed to converge on one body's orthogonality
  Hessian. The rerun, unchanged, completed (the numbers above). `energy_orth.project_psd` now solves the blocks on the CPU when that
  happens (`tests/test_abd_core.py`, 9 passed on CPU).

## 2026-12-21 · Phase 4 · Bending metal: the user's 19.5 tube with glue that turns soft, against the hip's own Bullet setup
- Scene: `RBD_19_5_bending_Metal.hip` (`/obj/tube1/rbdbulletsolver1`) exported by `experiments/phase4_bending_hip.py`
  (`--frames 72 --max-concavity 0.005`): a steel tube (density 8050) in 50 Voronoi pieces, 1303 glue bonds (impulse 5000 N·s, half-life
  0.1 s, propagation 1) that turn into Soft constraints (25 Hz, damping ratio 1, plastic: ratio 1 of rest length 0, rate 100; angular 5°,
  rate 100), dropped 3.6 m onto the hip's beam (a static piece). RODEO gets the pieces as convex parts (Convex Decomposition, 13790
  triangles); Bullet runs the hip unchanged (convex hulls, its own settings). `configs/phase4_bending.yaml` (Break as Houdini Glue on).
- RODEO, laptop RTX 4000 Ada (the compute machine was unreachable): 72 frames in 386 s (1072 ms/step, 11.2 iterations, 360 steps, none
  unconverged), 0.00 mm overlap; 469 bonds broke on landing (frames 22–23), all 469 turned soft. Bullet 1.4 s on the laptop CPU.
- Both bend the tube over the beam and keep it bent (`results/2026-12-21_phase4_bending/tube195/`, frames 24 and 72). Bullet kinks it
  at the beam and its far end stays nearly straight; RODEO bends it over a longer stretch and the far end droops lower (lowest piece
  centre 0.51 m, Bullet 0.82 m). Fastest piece in the last 0.5 s: RODEO 0.03 m/s, Bullet 0.06 m/s. Bullet's broken-bond count was not read.
- Two convex parts were taken for concave by `inset` (a nearly flat 0.2 cm³ sliver whose thin triangles point their planes the wrong
  way, and a part with a point on a hull face); a part whose points all lie on its convex hull, with the hull's volume, now uses the
  hull's planes (`tests/test_scene.py`, 11 passed on CPU).

## 2026-12-21 · Phase 4 · Scaffolding collapses: the user's 165-part scaffolding, stiff parts and glued joints, against Bullet
- `configs/phase4_scaffolding.yaml`, `experiments/phase4_scaffolding.py` (+ `_hip.py` in hython) → `results/2026-12-21_phase4_scaffolding/`.
  165 parts (`assets/scaffolding`, real masses per kind), 322 glued joints (closest points of parts within 2 cm). Both solvers collide
  with the same convex contact shapes (a standard's tube without rosettes, a ledger's hull, a base jack's plate and screw; one hull per
  part in Bullet); 64340 triangles after refine 0.4 m. RODEO: force glue 1 MPa · area, stiffness 2e8 Pa, no bending (owner: realistic
  collapses with minimal bending; bending is for the later magneto shot), cg, 120 fps × 5 substeps. Bullet: impulse glue 1000 N·s.
- RODEO on the laptop RTX 4000 Ada; Bullet on the laptop CPU (Houdini 21.0.671). 120 frames; 0 steps unconverged and 0.00 mm overlap in
  every RODEO run.
  | shot | RODEO broken | ms/step | Bullet broken | Bullet s |
  |---|---|---|---|---|
  | still | 0 / 322 | 559 | 1 | 6.0 |
  | kick (front base jacks out at 6 m/s) | 84 / 318 | 2090 | 207 | 15.0 |
  | hit (1 t block from 1.5 m above the top deck, 5 m/s) | 74 / 322 | 2464 | 227 | 22.3 |
  | snap (a bottom standard cut at 1 m) | 0 / 322 | 655 | 0 | 10.4 |
- Kick: both tip the whole scaffold forward onto its face; Bullet sheds planks and ledgers across the floor, RODEO lands as a frame with
  most joints whole. Hit: Bullet's whole scaffold comes apart into a floor-wide heap; in RODEO the block punches down through the decks
  of one bay to the ground and the frame stays up. Snap: one standard is redundant in this bracing; neither collapses.
- The free stair (no joints) slides down flat in Bullet by frame 24 and stays leaning in RODEO.

## 2026-12-21 · Phase 4 · Scaffolding collapses with weaker joints: the whole front row snapped, and the failures on the way
- `configs/phase4_scaffolding_breaking.yaml` → `results/2026-12-21_phase4_scaffolding_breaking/`; same scaffold, shapes and Bullet
  setup as the entry above. The user asked for RODEO to break more. In that run's still shot no joint stretched past 0.24 mm except
  the eight base jacks (2.6 mm), while the glue gave at 5 mm (strength / stiffness). Now 0.15 MPa (gives at 0.75 mm), base jacks and
  side brackets 8× (`joint_strength`, by name prefix); snap cuts all four front bottom standards at 1 m and knocks out their stubs
  (`free_lower`: the stubs keep no joints, 1.5 m/s outward). Laptop RTX 4000 Ada for RODEO; Bullet on the laptop CPU.
  | shot | RODEO broken | ms/step | iterations | not converged | Bullet broken | Bullet s |
  |---|---|---|---|---|---|---|
  | still | 0 / 322 | 547 | 7.4 | 0 | 1 | 6.4 |
  | snap | 272 / 308 | 4540 | 46.3 | 2 | 158 | 16.0 |
  | kick | 286 / 318 | 4249 | 45.2 | 1 | 207 | 15.9 |
  | hit | 275 / 322 | 7004 | 70.3 | 2 | 227 | 19.3 |
  0.00 mm overlap in all four. RODEO took 45 / 42 / 70 min of GPU for snap / kick / hit (5 s of shot each).
- All three now come down in RODEO, and it breaks more than Bullet in each. The scaffold comes apart as it falls and folds down into a
  compact heap near where it stood; Bullet's stays in larger frames that tip over and throws planks and tubes farther. In hit RODEO's
  block reaches the ground by frame 24, Bullet's is still near the top deck.
- Cost: a collapse is 8–13 times slower per step than standing (45–70 iterations against 7, once hundreds of loose parts touch); most of it
  in the first 2 s, while the parts are falling into each other.
- Failures kept: `brackets_fall/` (0.15 MPa with no bracket factor): the side brackets and their planks drop off under their own weight
  in the still shot (45 broken, 2543 ms/step, 2 unconverged, 6.7 mm overlap at most). `snap_resting/` (no `free_lower`): the cut
  halves rest on each other through contact and nothing happens in either solver (RODEO 0 broken, Bullet 3).
- `tools/houdini/solve_scene.py` now prints the broken count with each frame (`frame 24/120 (5 broken)`, still read by the node).

## 2026-12-22 · Phase 4 · The magneto shot: a force field tears the scaffold apart, lifts it, pulls it into a ball and drops it
- New energy `rodeo/constraints/field.py` (keys in `field_keys.py`, numpy only): each piece's centre is pulled toward a keyed
  target by a spring per unit mass capped at `max_accel`, V = m k s₀² (√(1 + s²/s₀²) − 1), plus drag γ/(2h) ‖q − q_start‖²_M;
  implicit, exact gradient and Hessian (FD and linearisation checks, a box that hangs g/(k√(1 − g²/a²)) below its target and
  falls freely when the field goes off: `tests/test_field.py`, 5 passed on the laptop GPU). Targets: `lift` (own start raised
  by height + jitter·u, scattered in a horizontal disc), `point` (a centre plus a ball of `spread`), `off`; random numbers per
  piece from (seed, CRC-32 of its name, key), so Bullet gets the same targets. Bullet: a POP Wrangle in its DOP network applies
  the same pull and drag to v and w each substep (`experiments/phase4_scaffolding_hip.py`).
- `configs/phase4_scaffolding_magneto.yaml` → `results/2026-12-21_phase4_scaffolding_magneto/`: the 165-part scaffold, glue
  0.01 MPa (a ledger joint gives at about 250 N; Bullet's glue 40 N·s, about that force held for a half-life), field on from
  0 s (lift 2.5 + 2 m, scatter 2.5 m, ω 4, 30 m/s², drag 2/s), gather from 2.4 s (to (3.9, 4.5, −0.5), spread 0.8 m, ω 3.5,
  25 m/s², drag 1.5/s), off at 4.2 s; 156 frames (6.5 s). Laptop RTX 4000 Ada; Bullet on the laptop CPU.
- RODEO: 322 of 322 joints broken (291 in the first 0.5 s), 0.00 mm overlap, 7 of 780 steps not converged, 8781 ms/step
  (70.6 iterations), 1.9 h. Bullet: 322 broken, 38 s. Both tear apart, float and gather; RODEO's ball is tighter and lands as
  a compact heap, Bullet's spreads wider. A piece still moves at 2.0 m/s in RODEO's last 0.5 s.
- Cost: the gather and the landing (frames 58–125, all parts packed together) ran at about 200 s a frame, against 20 s while
  the parts float apart. Rigid parts; bending (tubes cut into segments with plastic joints) is next.
- YAML 1.1 reads a bare `off` as false: the first run stopped on it; both sides now take false for off, and the config quotes it.

## 2026-12-22 · Phase 4 · Bending magneto, then the crunch shot: crushed in beats, wrapped, welded on contact (Bullet so far)
- Bending: `configs/phase4_scaffolding_magneto_bend.yaml` cuts standards, ledgers and diagonals into 3–4 segments (351
  bodies; 322 joints between parts, 186 inside tubes). Inside a tube: glue (RODEO 6 × strength_per_area, about 700 N or
  21 N·m on a standard) that turns into a plastic Soft constraint (30 Hz, angular 3 Hz, 2° threshold, rate 20/s), as
  Houdini's next_constraint_name Soft. A cut part's segments share their field targets (`field.group`). Convex cuts are
  closed by hull (trimesh's slicing needs shapely); pictures clip the triangles at the cuts.
- Bullet's glue breaks by impact and lighter segments hit less: at the rigid shot's 40 N·s the scaffold rose in one piece,
  at 20 it tore late, 10 (22 inside tubes) tore it as before; 101 of 186 tube joints soft by 1.25 s, all by 4.2 s.
  RODEO (laptop RTX 4000 Ada): 494 of 508 broken by frame 81 of 156, then about 15 min a frame with 351 bodies packed in
  the gather (20 s a frame while they float); stopped at frame 81 when the shot was replaced (no rollout).
- Crunch (`configs/phase4_scaffolding_crunch.yaml`, the user: no levitation, crushed into a ball with anticipation):
  new field target `scale` (starts scaled about a centre) gives three beats of wind-up (weak, scale up) and crush
  (strong, 0.12 s ramp); `wraps` lay eight ledgers (12 segments, 12 mm gaps, stiffer Soft) along four circles round the
  ball. Bullet only, laptop CPU. Glue 10 N·s: the first wind-up already broke every joint; 40 holds through it.
  Bands alone do not hold: they bend 120–155° but tangle at 0.2–1.4 m from the centre against 0.62–0.95 m targets, open
  to about 100° and the heap spreads when the field goes off. A ball at 0.95 m up (spread 0.55) lies as a flat heap.
- Weld on contact (`rodeo/constraints/weld.py`, `weld:` in the bridge config; tests/test_weld.py, 3 passed): at `at`
  every two touching bodies get an unbreakable glue bond where they touch. Bullet: Connect Adjacent Pieces on the state
  at `at` and a second solver from it. With the weld at 4.7 s (730 bonds at frame 114) and the ball at 1.4 m (spread
  0.8), the bundle keeps its shape after the field goes off at 4.8 s; still a mound rather than a round ball (straight
  2.5 m planks). Bullet 89 s. RODEO not run yet: packed most of the shot, it would take about a day on the laptop.

## 2026-12-22 · Phase 4 · The crunch shot in RODEO, against Bullet
- `configs/phase4_scaffolding_crunch.yaml` (423 bodies, 48,428 triangles, 838 joints; dt 1/120, 5 steps a frame, CG
  solver), laptop RTX 4000 Ada: 780 steps at 9.6 s, 2.1 h (not the day the entry above guessed), 0 not converged, no
  overlap; 401 joints broken, 876 weld bonds at 4.7 s. Bullet: 322 broken, 730 welded, 90 s. Both bundles keep their
  shape after the field goes off; RODEO's is bulkier, with the stair flights and planks standing out of it.
- Before it ran: the weld broke the CG solver's glued-pair clusters until it welded (fixed, ad69d9c); then the scaffold
  fell before the first beat: 1.0e4 Pa broke 398 joints in 0.5 s, and the wound ledgers fell 0.5 m because their end
  joints were sized by a 0.2 m segment's volume. Joints between cut parts now keep the uncut pair's area, glue 1.5e5 Pa,
  wrapped joints 15 × (b081ed3): nothing moves more than 5 cm before the first wind-up (Bullet: 24 loose pieces).
- Correction to the entry above: with the ball at 1.4 m and the bands at 0.9–1.15 m, the bands hardly wind in either
  solver: total turn along a wrapped ledger 15–61° in Bullet, 15–39° in RODEO (the 120–155° were the lower ball). The
  weld, not the bands, keeps the bundle's shape.

## 2026-12-22 · Phase 4 · Belts that wind: glue released into Soft at a set time (Bullet; RODEO run pending)
- `configs/phase4_scaffolding_crunch_bands.yaml` (the crunch results kept): twelve ledgers, three from each of four
  levels, wound as four horizontal belts round the heap's outline. Alone in the field (`configs/phase4_scaffolding_belts_alone.yaml`,
  `keep` only their segments) neither solver bent them: Bullet moves glued pieces as one and breaks glue only by hits;
  RODEO's glue at 15 × never gave. Soft from the start bent them alone but sagged 13 cm standing in the full shot: the
  field pulls a ledger only about twice as hard as its own weight, so no strength separates the two.
- `release` (`rodeo/constraints/switch.Release`, tests/test_switch.py; Bullet: a solver stage that hands the glue to
  its successor): the belts stay glued until 3.0 s, then their Soft joints take over. Bullet, laptop CPU, by Soft
  angular stiffness: 20 Hz crumples (turns 160–390° of 104–119°), 60 Hz / 1.5° adopted (52–210°, most 64–134°), 80 Hz
  bends too little (16–109°). Alone with the release at 0.05 s: RODEO 43–66° of 102–117°, Bullet 7–29°.
  Every try is under the results folder's variants/, with its config.
- Correction (all earlier Bullet runs with Soft joints: magneto_bend, crunch, the first belts): the hip wrote Houdini's
  `enableangular`, `enableplasticity` and `enableangularplasticity` as floats, which Bullet ignores, so those Soft joints
  had no angular spring and no plasticity; they are integers now (f166350). RODEO reads them either way.

## 2026-12-22 · Phase 4 · The villain shot: a comic-book villain deforms the scaffold (Bullet so far)
- `configs/phase4_scaffolding_villain.yaml` (the user: strong outer joints, the inner ones bend, it implodes a bit with
  good anticipation, then falls over). Joints between parts strong; at 0.45 s every joint inside a cut tube turns Soft
  (`release` with `within`). Beats as gestures: two shudders, a strain, a clench that squeezes and wrings (`scale` with
  new `twist`, degrees per m along an axis), a flick that leans it 25° over its front edge (new `turn`), let go at 3.8 s
  (tests/test_field.py). Whole planks keep the decks' length, so only the bottom level gives: it sinks, then falls.
- `configs/phase4_scaffolding_villain_crumple.yaml` (the user's sketch: diagonals kink, the middle pushed in, the ends
  curl; more segments, weaker planks that fracture): tubes cut about twice as fine (750 bodies, 907 joints), planks
  cut under `bend.fracture` (glue with no successor), `weak_joints` on planks, `release` as a list (tubes Soft at 0.45 s,
  planks snap at 2.1 and 2.45 s), the wring about the long axis. Bullet 280–310 s, laptop CPU. 10 Hz tubes wobbled at
  the first shudder and planks below 60 N·s broke before the clench; adopted 35 Hz, plank glue 200 / 80 N·s, a gentler
  squeeze: it crumples inward and wrung, then goes down into a tangle with loose boards. Tries under variants/.
- A release first also removed Bullet joints that had already turned Soft; releases act on glue only, as in RODEO.

## 2026-12-22 · Phase 4 · The belts crunch in RODEO, against Bullet
- `configs/phase4_scaffolding_crunch_bands.yaml` (459 bodies, 910 joints; dt 1/120, CG solver), laptop RTX 4000 Ada:
  780 steps, 0 not converged, no overlap; 398 joints broken, 132 released at 3.0 s, 294 handed to Soft, 982 weld bonds.
  11.5 s a step, slowed by Bullet runs sharing the CPU (the crunch without belts: 9.6 s). Bullet: 322 broken, 857 welded, 119 s.
- Turn along a belt ledger at the tightening key (4.3 s), against 102–119°: Bullet 52–210°, RODEO 188–351°. RODEO's
  belts curl into rings round the bundle and over-bend into zigzags; the same 60 Hz Soft is softer in RODEO than in
  Bullet. Close-ups with the belts in red: crunch/*_belts_closeup.mp4 and crunch/view_rodeo_f*.png.

## 2026-12-22 · Phase 1 baseline rerun · Newton's AVBD on Newton 1.9: the 20-stack stands, but does not rest
- `configs/phase1_avbd_newton19.yaml`: the tuned AVBD `final` grid and the `minimal` stacks of the 2026-12-11 entry,
  rerun on newton 1.9.0 / warp 1.20.1 (`tools/wsl/setup_newton19.sh`, no torch), same laptop RTX 4000 Ada, seed 0.
  AVBD only (NeDORigid needs the 1.8 newton-neural branch). Scripts unchanged but for optional torch/newton-neural
  imports and recording a case that cannot run. Output `results/2026-12-22_phase1_avbd_newton19/`.
- stack20 and stack20y stand in 15 of 16 runs (1.8: 0 of 16): top drift 0.3–34 mm, no penetration; one run at
  dt 1/120, 10 iterations falls (its repeat stands). None rests: the fastest box still moves at 2–68 cm/s at the end
  (best: 1/120 s, 30 iterations, 2 cm/s). The wall and nn_stack5 now hold at 1/120 s too; stack5, pile50, hulls50 as
  before. Repeats agree to the printed digit except that one fall. 0.3–0.9 ms a step (1.8: 0.3–2.0).
- Minimal stack (Newton only): 20 boxes stand in every case (drift 0.0–3.9 mm, rotation under 2.4°; 1.8: collapsed in
  every case at 1/300 s) but bounce at 2–23 cm/s; 10 boxes now rest (1.8: 6.6 mm creep); the deprecated hard-contact
  path is gone in 1.9 (`rigid_contact_hard` refused), recorded as an error.
- So the 2026-12-11 conclusion holds for Newton 1.8 only: on 1.9 AVBD keeps a 20-stack up, cheaply, but still no
  fast baseline brings it to rest; our projected Newton reference does.

## 2026-12-22 · Phase 4 · The crunch's Bullet half again, with Soft joints that work
- The crunch's Bullet run (2026-12-22, 89.8 s) predates f166350: its Soft joints had no angular spring or plasticity
  (the `enable*` flags were floats; see the correction above). Rerun, Bullet only, same config and hip build
  (`configs/phase4_scaffolding_crunch.yaml`, `--no-rodeo`), laptop CPU while the test suite ran on the same machine:
  156 frames in 113.2 s, 322 joints broken (as before), 875 welded at frame 114 (was 730). RODEO's run is reused for
  the side by side. Output `results/2026-12-22_phase4_scaffolding_crunch_bullet_fixed/`.
- With bending joints that hold, Bullet's bundle ends tighter and taller: the tubes no longer splay out as loose sticks
  (frame 156 against the old run's). The four wrapped ledgers measured by the same script end within 0.65–0.83 m of
  the ball's centre (was 0.68–1.52 m) and sweep 41–144° round it (was 118–185°): pulled in, not wound further.
- So the README's crunch comparison now uses this run. Other Bullet runs with Soft joints before f166350 (the bend
  shot, the first belts) were not rerun; their entries carry the correction above.

## 2026-12-22 · Release check · The full test suite from a fresh clone of the public main
- After the repository went public: `git clone` of `main` at `69b6822` (the Phase 4 merge) from GitHub, the NeDO
  submodule fetched fresh at `50b39c7`, no example meshes and nothing else from the working checkout; main
  environment, `tools/wsl/py.sh -m pytest tests`, laptop RTX 4000 Ada, nothing else on the GPU.
- 199 passed, 0 failed, 0 skipped, 44 min 24 s. Two warnings, both deprecation notices inside Warp. So the suite runs
  from what a reader downloads.
- A first attempt never ran: it cloned while the repository was still private, and git waited for a login. The check
  script now sets `GIT_TERMINAL_PROMPT=0`, so such a clone fails at once.

## 2026-12-24 · Phase 4 · Where a step's time goes, and half of it removed: contact terms as Warp kernels
- Profile (throwaway script, laptop RTX 4000 Ada, conjugate gradients): PyTorch's kernels kept the GPU busy 4 of 37 ms an iteration on 50 hulls,
  6 of 29 on 1000 just landing, 26 of 126 on the packed magneto scaffold at 1.7e9 N/m (NeDO's collision kernels not counted). The rest is
  Python launching about 1700 to 7500 GPU calls an iteration. Contact evaluation was about half; the linear solve a third on the scaffold.
- Change 1 (`bddd4e5`): `rodeo/contact/pair_kernels.py`, the float64 pair geometry, energy and gradient in one launch per term.
  Same formulas; `tests/test_pair_kernels.py` compares them with the PyTorch versions on 35,000 random pairs (every closest-point
  region, parallel edges) and on real contacts. `--deterministic` keeps the contact sums in PyTorch (the kernels add in no fixed order).
- Change 2 (`08f59b9`): a truncated update that points uphill goes to the per-group fallback first. Before, all 12 step sizes were
  tried on it in vain, in 31 of 105 iterations of one scaffold step. It is still tried if the fallback fails.
- `configs/phase4_contact_kernels.yaml` → `results/2026-12-24_phase4_contact_kernels/`: single steps from the same saved states, 3 alternating
  runs, laptop RTX 4000 Ada, dt 1/120. ms/step before / kernels / both: 50 hulls Newton 797 / 383 / 403, cg 861 / 415 / 423; 1000 hulls cg
  2462 / 1314 / 1339; packed scaffold cg (165 bodies, 64,340 triangles) 11154 / 6092 / 5523. All steps converged.
- Whole shot, the glued Houdini wall (`configs/phase4_contact_kernels_wall.yaml`, 3 runs each): 722 ± 9 → 323 ± 11 ms/step; 15.5 iterations,
  79 broken and zero penetration in all six. Two `--deterministic` runs: identical rollouts, 485 and 510 ms/step.
- Reading: the kernels are the gain, 1.8 to 2.1 times on single steps. Change 2 halves the energy evaluations on the scaffold (8.1 → 4.2 an
  iteration), but they are cheap now: 43.0 → 40.5 ms an iteration there, nothing on the piles, and less than the runs differ among themselves.
- End states agree to 3 µm on the piles. One scaffold run ended with a bracket 2.2 mm elsewhere. Repeating that step: it has more
  than one converged end state, and both orders of the line search reach the other ones (old 2 of 34 runs, new 5 of 31; 28 of each from repeats,
  half of them in `summary.md`, half from a throwaway script). The 2.2 mm one has the slightly lower energy. Too few to say the rates differ.
- The scaffold is the magneto rollout's frames 90 and 110 without its field and joints, so not the shot's own cost.
- Full suite: 212 passed, 0 failed, 0 skipped, 15 min 27 s with five files at a time on the laptop (`08f59b9`; only docstrings changed since).
- Next, not started: the same for the linear solve, by the profile above now the largest part on the scaffold; contact stiffness raised only
  where it is needed (one scaffold step took 45 iterations at 1e7 N/m, 105 at the shot's 7e8; starts one step apart, one run each).
