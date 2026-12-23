# RODEO: handoff for Claude Code

> Renamed from RBD-NeDO on 2026-12-11: RODEO = Rigid-body Optimizer for Destruction, Extending NeDO. Package `rbdnedo` is now `rodeo`.

**Owner:** Brandon Young (@byvfx)
**Plan board:** https://claude.ai/code/artifact/8e7d9ceb-096f-415f-8ae0-a84d3b1bfc44
**Status (2026-12-20):** Phases 0 to 3 closed, Phase 4 in progress. Phase 2 ended in the hybrid, not the network alone
(§7). Owner decision, 2026-12-20: once Newton was tuned the hybrid no longer paid, so RODEO is presented as a classical solver and
the network is written up as a negative result; Newton stays the node's default, with conjugate gradients offered for large scenes. This file is the plan as written on 2026-12-10, with dated owner decisions added; where things stand is in
`README.md`, what was measured in `EXPERIMENTS.md`.

> **Kickoff prompt (used on 2026-12-10, kept for the record):**
> Read `HANDOFF.md` end to end before doing anything. Then set up the repo layout in §6 and complete Phase 0 (§7). Follow the working rules in §9. Stop at the end of Phase 0 and report the results table. Don't start Phase 1 until I say go.

---

## 1. Goal

Build a **learned rigid-body + fracture solver** by taking NVIDIA/DUT's **NeDO** (Neural Deformable Optimizer), a learned iterative cloth solver, and moving it from per-vertex cloth to **per-body rigid dynamics**, using Affine Body Dynamics (ABD).

The deliverable order:

1. Research implementation in **Python + NVIDIA Warp** (+ PyTorch for the network).
2. **Houdini solver SOP** first. Packed prims + constraint network in, transforms out.
3. **Rust port** later, once the method is proven. Out of scope for this handoff.

**Success:**
- The learned solver reaches a **lower residual per millisecond than an AVBD-style block-descent baseline** on stacking and rubble scenes.
- **Zero intersections** per frame.
- **No visible jitter or creep** at rest.

---

## 2. What NeDO actually is (verified from the paper and repo, Dec 2026)

Read this before designing anything. Several details are non-obvious and drive the design.

- **Paper / page:** https://zhoujingyu.com/nedo/ · PDF: https://zhoujingyu.com/nedo.pdf
- **Code:** https://github.com/zhojyu/nedo (Apache-2.0)
- **Authors:** Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen.

**What it optimizes.** Each time step minimizes the implicit-Euler **incremental potential** `E(x) = ½‖x − x̃‖²_M + h²·Ψ(x)` iteratively. The network proposes each iteration's update.

**Network inputs.** Per vertex, it sees *only*:
- the current energy gradient;
- the gradients from the previous `k_his` iterations;
- the displacements from the previous `k_his` iterations.

With `k_his = 3` that is 21 channels, all 3D vectors. Gradients are normalized by the RMS of the current gradient over the whole mesh. Past displacements are divided by the previous global scale.

It gets **no** mass, material, positions, Hessians or deformation. This is why it generalizes to new energies: they only enter through the gradient.

**Graph.** Nodes are mesh vertices; edges are mesh edges only. **Contact is not an edge type.** It enters only through the gradient.

**Architecture** (113,574 params total):
- encoder MLP to a 96-wide latent;
- **one** aggregation step: mean of neighbour latents → MLP with LayerNorm and 4× expansion → residual add;
- **direction head:** LayerNorm + MLP → one 3D direction per vertex;
- **scale head:** mean-pool → MLP → scalar `l`; `scale_k = scale_{k−1} · exp(l)`.

**Update rule.** `x ← x + T(scale · direction)`, where `T` is **DAT** (Divide and Truncate) penetration truncation, adapted from NVIDIA Newton.
- There is **no line search**.
- After truncation, the scale is corrected using the displacement that was actually applied, and history stores that applied displacement (Algorithm 1).
- The step length is **one global scalar**. The paper reports that a per-node scale diverged.

**Training.**
- Unsupervised: the loss is the incremental potential after one update. Backprop goes through **a single iteration** only. **DAT is not used during training.**
- A pool of sim instances is rolled forward with the network itself. Each instance gets an iteration budget of 10, 20 or 30, and rollout horizons follow a curriculum from 1 to 128 steps. Per-instance gradients are normalized.
- Optimizer: Muon, 5×10⁵ steps, cosine decay, batch 8, pool 12.
- Runtime and memory: README says ~48 min and **~9–10 GB GPU memory** on a 4090; the paper says 98 min.

**Profile.** Collision detection is 53.5% of step time and the network forward pass is 15.8%. The network is not the bottleneck.

**Repo layout** (root): `nedo/{collision,energy,nn,solver,train}`, `infer.py`, `render.py`, `train.py`, `prepare_data.py`, `config.yaml`, `train.yaml`, `environment.yml`, `checkpoints/2026-12-05.pt`, `examples/configs/*.yaml`.

- Relevant examples: `squishy-ball`, `beam-stiffness-ratio`, `beam-mass-ratio`, `sphere`, `teapot-random`.
- Example meshes come from a Dropbox archive that is unpacked next to the repo as `nedo-examples/`. Links are in the README.

**Newton integration.** The README says NeDO is being integrated into NVIDIA Newton as `SolverNeDO`. **Check its status** (§11): if it has landed, Newton may be a cleaner host than the standalone repo.

---

## 3. Core design: RBD on top of NeDO

### 3.1 Body representation: Affine Body Dynamics (12 DOF)

Each body `b` has `q_b = (p, a1, a2, a3)` ∈ R¹²: a translation and the three columns of an affine matrix `A`. World vertex positions are `x_i = p + A·x̄_i`, where `x̄_i` is the rest position relative to the centre of mass.

- **Jacobian:** `Δx_i = J_i Δq`, with `J_i = [I₃ | x̄_i,x·I₃ | x̄_i,y·I₃ | x̄_i,z·I₃]` (3×12). It is linear and constant per vertex.
- **Mass matrix:** `M_b = Σ_i m_i J_iᵀJ_i`. Compute it from rest moments: mass, first moment (zero at the COM) and second moment. Precompute per body by volume integration of the closed mesh, using the divergence theorem.
- **Rigidity:** the orthogonality energy `V_orth = κ · V_b · ‖AᵀA − I‖²_F`, with κ very stiff. Start near the ABD paper's value (Lan et al. 2022, "Affine Body Dynamics"), then sweep it.
- **Incremental potential:**
  `E(q) = ½ Σ_b (q_b − q̃_b)ᵀ M_b (q_b − q̃_b) + h²·[ Σ V_orth + Ψ_contact(x(q)) + D_friction + Σ V_glue ]`

**Why ABD:** every term is a smooth energy of q, so RBD becomes exactly the kind of minimization NeDO solves. True 6-DOF rigid with quaternions makes rotation updates nonlinear, which is a bad fit for a step-direction network. Stiff tets need far too many DOF per chunk and wobble.

### 3.2 Reuse NeDO's vertex-level contact, project to bodies

**Don't write new contact energies.** Do this instead:

1. Build each body's surface mesh in world space: `x = p + A·x̄`.
2. Evaluate NeDO's existing contact (and friction) energy and gradient **per vertex**, using `nedo/energy` and `nedo/collision`.
3. Reduce to body DOF: `g_b = Σ_{i∈b} J_iᵀ g_i`, plus the inertia, orthogonality and glue gradients, which are computed directly in q-space.

### 3.3 Body-level truncation (rigidity-preserving DAT)

Per-vertex DAT would truncate different vertices of the same body by different amounts and break rigidity. Instead:

1. Compute the proposed per-vertex displacement `Δx_i = J_i Δq_b`.
2. Run DAT to get each vertex's allowed fraction `α_i ∈ [0, 1]`.
3. Use `α_b = min_{i∈b} α_i` and apply `q_b ← q_b + α_b·Δq_b`.

Then correct the scale and history with the applied displacement, exactly as NeDO's Algorithm 1 does.

### 3.4 The learned optimizer for bodies

Two variants. Build them in this order.

**(A) Zero-shot "pseudo-node" mapping, which reuses the pretrained checkpoint.**
- Map each body to **4 nodes**: `p`, `a1`, `a2`, `a3`. Each has a 3D gradient and displacement history, which is exactly NeDO's input format.
- Connect the 4 nodes of a body as a K4 clique.
- Add **contact edges** between nodes of bodies in active contact, and **glue edges** between glued bodies. Rigid bodies have no mesh edges between them, so without these the graph is disconnected.
- Run the pretrained network unchanged.
- This is a cheap experiment and tells us early whether NeDO's learned "optimizer prior" transfers.

**(B) Trained body GNN.**
- Same skeleton as NeDO: encoder → one or more aggregations → direction head + global scale head.
- **Node = body**, with input = normalized 12-D gradient + history.
- Normalize the translation block and the affine block **separately**, because they have different units. Alternatively, scale the affine block by the body radius. Make this configurable.
- Edges are contact + glue.
- **Expected change vs NeDO:** rubble needs information to travel across many bodies (force chains), so test 1 vs 2–4 aggregation steps. NeDO found 1 enough for cloth; that may not hold here.
- Global scale: start with one scalar like NeDO. If disjoint islands fight over it, try a **per-island** scale (connected components of the contact graph). Don't use per-body scale, which diverged in the paper.

### 3.5 Glue fracture (Phase 3)

- Pre-fracture with Voronoi. Adjacent pieces get glue constraints: an anchor-point spring energy `V_glue = ½k‖x_a(q_a) − x_b(q_b)‖²`, plus an optional angular term.
- **Break glue only between time steps**, never mid-solve, so the energy is fixed during each step's iterations.
- Break criterion: strain or estimated impulse over a threshold. Optional cluster hierarchy later.

---

## 4. Environment and constraints

> Update: the laptop has an RTX 4000 Ada, 12 GB. A second computer (RTX 4070 Ti SUPER, 16 GB) runs the long jobs since
> 2026-12-17. The solver stays in WSL for Houdini too (owner decision, 2026-12-14).

- **GPU: laptop RTX A4000, 8 GB.** NeDO's training reportedly uses ~9–10 GB, so expect to cut batch and pool size: start at batch 4 and pool 6, and use bf16 for the network if needed. Inference fits easily.
- **OS:** the laptop is very likely Windows. NeDO is tested on Linux/CUDA 12, so **do research work in WSL2 (Ubuntu)**. For the Houdini SOP later (Phase 4), Warp has native Windows wheels and will run inside Houdini's Python on Windows.
- **Stack:** Python, NVIDIA Warp (kernels, collision), PyTorch (network). Get versions from NeDO's `environment.yml` and match them.
- **Houdini is the first consumer.** Exports must load into Houdini cleanly (§7, Phase 1.5).
- **No external datasets needed.** Training scenes are procedural, so there is no SMPL/HOOD license issue.

---

## 5. Definitions of the metrics (implement these in `rodeo/metrics.py`)

| Metric | Definition |
|---|---|
| Relative residual | ‖∇E(q_k)‖ / ‖∇E(q_0)‖ at each iteration k of a step. Report vs iterations **and** vs wall-clock ms. |
| Intersections / frame | Count of intersecting triangle pairs between different bodies at the end of each step (BVH + tri-tri test). Must be 0. |
| Rigidity drift | max_b ‖A_bᵀA_b − I‖_F per frame. |
| Stack drift | Horizontal displacement of the top box after 10 s of a resting stack. |
| Creep | Mean body speed over the last 2 s of a scene that should be at rest. |
| Effective FPS | Simulated frames per wall-clock second at a 60 Hz render target (substeps included). |

Always log `dt`, iterations per step, body count, triangle count and GPU model alongside results.

---

## 6. Repo layout to create

*(The plan. The layout as built is in `README.md`.)*

```
rodeo/                      # checkout folder (was rbd-nedo/)
  CLAUDE.md                 # short: points to HANDOFF.md + working rules
  HANDOFF.md                # this file
  EXPERIMENTS.md            # append-only experiment log (date, config, result, conclusion)
  pyproject.toml
  third_party/nedo/         # git submodule of zhojyu/nedo — DO NOT EDIT
  rodeo/
    abd/        rest_moments.py, mass.py, energy_inertia.py, energy_orth.py, energy_glue.py
    contact/    nedo_bridge.py (vertex contact via NeDO → J^T projection), truncation.py (body-level DAT)
    solvers/    newton.py, block_descent.py (AVBD-style), learned.py (pseudo-node + body GNN)
    nn/         body_gnn.py, pseudo_node.py
    scenes/     primitives.py, stack.py, pile.py, wall.py, voronoi.py, tetmesh.py
    io/         npz_cache.py, usd_export.py
    metrics.py
    viz.py      # pyvista or polyscope preview + mp4
  configs/      # YAML per scene/experiment
  experiments/  # one script per experiment, thin, uses configs/
  results/      # <YYYY-MM-DD>_<name>/ metrics.json, plots, mp4 (gitignored except summaries)
  tools/houdini/  # Python SOP loader, later the solver SOP
  tests/
```

---

## 7. Phases, tasks and acceptance criteria

### Phase 0: zero-shot probe *(do this now, then stop)*

**0.1 Environment**
- Set up WSL2 Ubuntu and the conda env from NeDO's `environment.yml`.
- Download the examples archive.
- Run `infer.py` + `render.py` on `squishy-ball`, `beam-stiffness-ratio` and `sphere`.
- Record ms/step and effective FPS on the laptop A4000 in `EXPERIMENTS.md`.

**0.2 Learn the scene format**
- Read `examples/configs/squishy-ball.yaml` and the code paths in `infer.py` and `nedo/solver` that load volumetric (tet) bodies, colliders and material parameters.
- Write a short note in `EXPERIMENTS.md` on how to define a tet body, a static ground and the stiffness (E) for a custom scene.

**0.3 Stiff-tet rigid probe** (uses NeDO unchanged)
- Generate tet meshes for:
  - (a) one cube dropped on a ground plane;
  - (b) a 5-cube stack;
  - (c) a 20-cube stack;
  - (d) 50 random Voronoi chunks dropped into a pile.
- Tetrahedralize with a pip-installable tool, `tetgen` or `pytetwild`. Choose one and note it.
- Sweep Young's modulus over {1e5, 1e6, 1e7, 1e8, 1e9} Pa and iterations over {5, 10, 20, 30}.
- Run with NeDO's checkpoint and record:
  - rigidity drift (use the best-fit affine transform per chunk);
  - stack drift and creep;
  - intersections;
  - effective FPS;
  - where it fails (NaN, explosion, collapse).

**0.4 Report** a results table plus 2–3 mp4s (the best and worst cases), and answer:
- How stiff can it go before diverging?
- Does the 20-stack hold?
- Is the "tets as rigid" path viable as-is? (Expected: no, too wobbly or slow. This becomes the baseline we beat.)

**Exit:** a results table in `EXPERIMENTS.md`. **Stop and report.**

### Phase 1: ABD core + reference solvers in Warp

1. **Rest moments and mass matrix** from closed triangle meshes (divergence theorem).
   *Test:* a unit cube's mass and inertia match the analytic values.
2. **Energies.**
   - Inertia, orthogonality (with its q-space gradient and 12×12 Hessian), gravity.
   - Contact and friction via `nedo_bridge` (vertex-level → `Jᵀ`).
   - A static ground plane.
   *Test:* finite-difference gradient checks for every energy.
3. **Reference solvers.**
   - (a) Projected Newton over all bodies: block-sparse Hessian, PSD projection, line search, with CG or direct solve. This is ground truth.
   - (b) AVBD-style block descent: per-body 12×12 local solves with graph colouring, plus augmented-Lagrangian contact. See Giles et al., "Augmented Vertex Block Descent", SIGGRAPH 2025. Check whether Newton already ships something usable (§11) before writing one.
4. **Scene generator:** boxes, random convex hulls, Voronoi pieces of a slab and a sphere, stacks, piles, and a wall of bricks. Seeded and deterministic.
5. **Export:** per-frame `(p, A)` per body to `.npz`, plus a tiny **Houdini Python SOP** in `tools/houdini/` that loads it onto packed prims (set the transform intrinsic and P by `name`). Optionally, USD export of xforms via `usd-core`.
6. **Pseudo-node zero-shot test (§3.4 A):** run NeDO's pretrained network on ABD scenes through the 4-node mapping with body-level truncation. Compare it to both reference solvers.

**Exit:**
- converged reference sims for the benchmark scenes;
- residual-vs-time plots for Newton, block descent and pseudo-node NeDO;
- all gradient tests passing;
- one scene visibly correct in Houdini.

### Phase 2: trained body GNN

- Implement §3.4 B, mirroring NeDO's training recipe: unsupervised loss = incremental potential after one update, an instance pool, a horizon curriculum of 1 → 128 steps, iteration budgets {10, 20, 30}, and the Muon optimizer if available (fall back to AdamW).
- Fit the 8 GB budget.
- Ablations:
  - aggregation steps 1 vs 2 vs 4;
  - global vs per-island scale;
  - normalization variants;
  - pretrained-init (pseudo-node) vs from scratch.

**Exit (= the board's go/no-go gate):**
- a 20-box stack and a 500-piece rubble pile settle with **no jitter or creep in ≤ 20 iterations**;
- **zero intersections**;
- **lower residual per ms than block descent**.

**If no-go:** ship a **hybrid** where the GNN provides warm-start iterations and a few block-descent iterations finish each step. Measure whether it is still faster than block descent alone.

**Gate outcome, 2026-12-12 (owner decision): no-go for the network alone, hybrid accepted.** Zero intersections and
residual per ms are met by the hybrid (20 network iterations, then up to 5–10 block-descent iterations, step
scale per contact island, weights of run `fresh4`); the 20-stack still creeps 5–11 mm/s at this budget.
Numbers and videos: `results/2026-12-12_phase2_gate/`, EXPERIMENTS.md of the same date.

### Phase 3: glue fracture

- Voronoi pre-fracture.
- Glue constraints (§3.5).
- Breaking between steps.
- Tests: a wall hit by a ball, a glass dropped on the floor, and a slab under a heavy weight.

**Exit:** plausible breaks with zero intersections. Retrain or fine-tune with glue in the scene distribution if needed.

**Owner decision, 2026-12-11: cover the Bullet constraint set, to publication standard.** Phase 3 is not glue
alone. Lists checked on 2026-12-11 against the SideFX constraint-network pages (Houdini 22.0 docs) and the
Bullet source tree (`src/BulletDynamics/ConstraintSolver`).

- *Tier 1, what Houdini's Bullet solver takes from a constraint network* (needed for the Phase 4 A/B):
  Glue (strength, half-life, propagation), Hard, Spring (strength, rest length, damping), Bullet Soft
  (stiffness as a frequency, damping ratio, angular stiffness and damping, plasticity), Cone Twist (twist
  and two swing limits, soft limits, motor to a target pose), Slider (slide range, max rotation). Each with
  `constraint_type` `position` / `rotation` / `all`.
- *Tier 2, Bullet library joints beyond that*: point-to-point, hinge (limit, motor), generic 6-DOF with
  per-axis limits, the two 6-DOF spring variants, fixed, universal, hinge2, gear. Plan: one 6-DOF joint
  energy (each of 3 linear and 3 angular axes free, locked, limited or sprung, with an optional target)
  of which the named joints are presets; that universal and hinge2 reduce to it is my reading, not yet
  checked in their headers. Gear couples two angular velocities and has no obvious energy form: last, and
  possibly out, to be said plainly if so.
- *Attributes to read and write* (names as in the SideFX docs): `constraint_name`, `constraint_type`,
  `next_constraint_name`, `next_constraint_type` (the switch when a constraint breaks), the `broken`
  primitive group, anchor attributes (`name`, `P`, `condof`, `condir`, `orient`, …), and the feedback
  attributes `force`, `distance`, `torque`, `angle`, `impact`.
- *Switching*: between time steps only (§3.5); in Houdini only glue is broken by the solver itself, other
  breaks are rules on the feedback attributes. A released animated body keeps its animation's velocity.
- *Known mismatch to state in any write-up*: Bullet's constraints are velocity-level impulses tuned by
  ERP, CFM, softness and bias; ours are energies with stiffness and damping. Those parameters have no
  one-to-one counterpart and will be mapped, not copied.
- *Standard*: every energy gets gradient and Hessian finite-difference checks and unit tests before use; one
  validation scene per constraint type, run here and in Houdini's Bullet solver on the same input; several
  seeds; the run-to-run non-reproducibility found in Phase 2 (EXPERIMENTS.md, 2026-12-11) fixed or
  quantified before any published number.
- Order: glue and spring first, then hard and soft, then cone twist and slider, then Tier 2. The body
  network needs constraint edges as input and retraining; the reference solvers take the energies as they
  are. Details of each energy are still to be designed (`IDEAS.md` has the first notes).

### Phase 4: Houdini solver SOP

- A Python SOP, or a Solver SOP wrapper, running the Warp solver in Houdini's Python on Windows.
- Inputs: packed prims (with `name`) and constraint-network geometry for glue.
- Outputs: the transform intrinsic + P.
- Parameters: dt, substeps, iteration budget (previs ↔ final), glue strength, break threshold.
- A/B it against the RBD Bullet Solver on the same scene.

**Exit:** one production-style destruction shot.

**Owner decision, 2026-12-14:** the solver is not run in Houdini's own Python. It stays in WSL (here or on another
computer over SSH) and a Houdini asset talks to it through scene and rollout files.

**State, 2026-12-20:** built: the bridge and the `RODEO Solver` asset (glue only), the A/B against Bullet on the glued wall
and on three hard contact scenes. Open: the other constraint types in the bridge, the production shot.

*(Phase 5, the Rust port, is out of scope here.)*

---

## 8. Risks to watch (and how they'll show up)

1. **Deep stacks / force chains.** Local message passing only sees neighbours. *Signal:* the bottom of a stack sinks or slides, and residual plateaus at low iteration counts. *Mitigations:* more aggregation steps, a coarse graph level, the hybrid fallback.
2. **Resting contact + static friction.** *Signal:* creep and jitter at rest. Check the friction model, the lagged-friction update and the `dt` choice.
3. **High-speed impacts.** *Signal:* tunnelling or massive truncation stalls, where `α_b ≈ 0` repeatedly. Log the `α_b` stats.
4. **Global scale with heterogeneous scenes.** *Signal:* one fast island forces tiny steps everywhere. Try per-island scale.
5. **Mass and stiffness ratios.** Heavy debris on light pieces, and a stiff κ. Use the `beam-mass-ratio` / `beam-stiffness-ratio` analogues as tests.
6. **8 GB VRAM.** If training OOMs, reduce the pool and batch, use activation checkpointing, or shrink the scenes before shrinking the model.

---

## 9. Working rules for Claude Code

- **Never edit `third_party/nedo`.** Put wrappers and patches in `rodeo/`. If NeDO itself has a bug, write it up in `EXPERIMENTS.md` and ask.
- **Every experiment is reproducible:** a config in `configs/`, a thin script in `experiments/`, outputs in `results/<date>_<name>/` (`metrics.json` + plots + mp4), and a 3–5 line entry in `EXPERIMENTS.md` covering what was run, the key numbers and the conclusion.
- **Test the math first:** finite-difference gradient checks for every energy, and unit tests for rest moments and Jacobians, before building on them.
- **Deterministic seeds** everywhere. Record GPU, dt, iterations, body/tri counts with every result.
- **Stop at phase boundaries** and at the Phase 2 gate. Report with a table plus videos. Don't continue on your own.
- **Ask before:** adding heavy dependencies, changing the body representation, or changing the success metrics.
- Commit small and often with clear messages. **Don't push to a remote unless asked.**
- Prefer Warp kernels for per-vertex and per-body work. Use PyTorch only for the network and training. Keep Warp↔Torch transfers zero-copy (`wp.to_torch` / `wp.from_torch`).

---

## 10. Decisions already made

| Decision | Choice |
|---|---|
| Body representation | ABD, 12 DOF (alternatives rejected: 6-DOF quaternion rigid, stiff tets) |
| First consumer | Houdini SOP; in-engine later |
| Language | Python + Warp first; Rust after the method works |
| Training GPU | Laptop RTX 4000 Ada (12 GB); planned for an A4000 (8 GB) |
| Learned solver (2026-12-12) | Hybrid: 20 network iterations, then a classical finisher. Network alone: no-go |
| Houdini (2026-12-14) | Solver stays in WSL; an asset exchanges files with it |
| Fracture | Pre-fractured Voronoi + breakable glue energies (no runtime remeshing) |
| Contact | Reuse NeDO's vertex contact + DAT, projected to bodies; body-level truncation |

## 11. Unknowns to verify early (don't assume)

*(All four were answered in Phases 0 to 2: see `EXPERIMENTS.md`, 2026-12-10 and 2026-12-11.)*

- Whether `SolverNeDO` has landed in NVIDIA Newton, and whether Newton already has a usable ABD or AVBD rigid solver to serve as a baseline or host.
- Exactly how NeDO's configs define volumetric bodies, colliders and materials. Read the code (Phase 0.2).
- Whether NeDO's contact energy and DAT can be called on an arbitrary vertex/triangle buffer that is rebuilt every iteration, as §3.2 requires, or whether they assume fixed topology per scene.
- The real training memory with reduced batch and pool on 8 GB.

## 12. References

- NeDO: https://zhoujingyu.com/nedo/ · https://zhoujingyu.com/nedo.pdf · https://github.com/zhojyu/nedo
- Lan et al. 2022, *Affine Body Dynamics: Fast, Stable & Intersection-free Simulation of Stiff Materials* (ACM TOG / SIGGRAPH).
- Giles et al. 2025, *Augmented Vertex Block Descent* (SIGGRAPH).
- Chen et al. 2024, *Vertex Block Descent* (SIGGRAPH).
- NVIDIA Warp: https://github.com/NVIDIA/warp · NVIDIA Newton: https://github.com/newton-physics/newton
