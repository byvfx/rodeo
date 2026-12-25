# RODEO

**R**igid-body **O**ptimizer for **D**estruction, **E**xtending Ne**DO**.

**[Watch the shots, benchmarks and the lab log on the docs site →](https://byvfx.github.io/rodeo/)**

*Extending* here means NeDO's contact model: its collision detection, friction and intersection-free truncation, carried
over from cloth vertices to rigid bodies. NeDO's learned optimizer was tried on rigid bodies as well and did not carry over.

[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20RODEO-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/byvfx)

A research solver for rigid bodies and fracture, with a Houdini solver node for destruction shots. It started as an attempt to
put a *learned* optimizer in front of a classical one: take [NeDO](https://zhoujingyu.com/nedo/), a learned optimizer for cloth
and soft bodies, and move it from one node per vertex to one node per rigid body, using Affine Body Dynamics (12 degrees of
freedom per body). The learned part did not pay (see [The network: a negative result](#the-network-a-negative-result)).
What remains is a classical solver: affine bodies, NeDO's contact, a truncation that keeps every iterate free of
intersections, and breakable glue and joints, solved by Newton's method.

> **Status: work in progress, Phase 4 of 4.** The classical solver, the breakable constraints, the trained network and the
> Houdini node exist and are tested. Once the classical solver was tuned, the network no longer made it faster, so RODEO is
> now presented as a classical solver. Against a carefully set up Bullet, RODEO never lets pieces overlap
> and Bullet does, by up to 1.1 mm; RODEO is 2 to 8 times slower on the three scenes below.

![Final frames of four benchmark scenes](docs/reference_scenes.png)

*Four of the benchmark scenes after 2 s, solved by this repository's projected Newton reference solver: a 20-box
stack, a 39-brick wall, 50 Voronoi chunks and 50 random convex hulls.*

## What "success" means

From the spec ([HANDOFF.md](HANDOFF.md)), the learned solver has to:

- settle a 20-box stack and a 500-piece rubble pile with no jitter or creep in 20 iterations or fewer;
- leave zero intersections per frame;
- reach a lower residual per millisecond than an AVBD-style block-descent baseline.

These were written for the learned solver. The last two were met by the hybrid, the first was not (see Phase 2 below). The
classical solver settles the stack and has no intersections, but needs more than 20 iterations a step.

## Where it stands

| Phase | Content | State |
|---|---|---|
| 0 | NeDO unchanged on stiff tetrahedral "rigid" bodies | Done. Not viable: wobbly when soft, bouncy when stiff, and the 20-stack never holds. |
| 1 | Affine-body core, contact, reference solvers, scenes, export, benchmark | Done. Rollouts are checked inside Houdini, Blender and Godot. |
| 2 | Trained body network with contact and glue edges | Done. Gate: the network alone is a no-go, the hybrid (network, then a classical finisher) is accepted. |
| 3 | Breakable glue and the Bullet constraint set | Done with the Newton solver: glue, hard, soft, spring, cone twist, slider, the six-axis joint and its presets, gear. The network knows glue and springs; training it on joints did not help. |
| 4 | Houdini solver node, comparison with Bullet, a production shot | In progress. The node and the comparison exist; the node reads glue, Soft constraints and glue that turns soft (bending metal). First shot (a concrete tube into a post) solved. It stopped dead at the post; the cause (a contact pressed flat, and glued neighbours checked against each other) is fixed by two node settings, and it now rolls on as in Bullet. Bending metal (a steel tube dropped over a beam) and three scaffolding collapses (165 glued parts: base jacks kicked out, a heavy block on the top deck, a snapped standard) run against Bullet, with strong joints and with weaker ones that come apart. A force field (keyed pulls with drag) drives the magneto shot: the scaffold torn apart, lifted, pulled into a ball and dropped, in RODEO and in Bullet. Bending (tubes cut into segments with glue that turns into plastic Soft joints) and the crunch shot (crushed where it stands in beats, wrapped in bands, welded on contact so it keeps its shape) run in Bullet; the crunch also in RODEO (2.1 h on the laptop, against about 2 min for Bullet; Bullet runs before 2026-12-22 had Soft joints with no bending stiffness, and the rerun with them fixed packs a tighter bundle). Timed releases let the bands curl into belts (RODEO and Bullet), and two "villain" shots in Bullet wring and crumple the scaffold with planks that fracture; see EXPERIMENTS.md. |

### Choosing a solver

The same Newton steps can be solved two ways, and the node offers both. *Newton* factors one dense matrix for the whole scene.
*Newton, conjugate gradients* (`kind: block, inner: cg`) solves the same system iteratively, without that matrix. On every scene
Newton was checked on, both give the same result (`results/2026-12-20_phase4_classical_default/`, RTX 4070 Ti SUPER, one run each):

| Scene | Newton, ms/step | Conjugate gradients, ms/step | Same result |
|---|---|---|---|
| Stack of 20 boxes | 225 | 297 | yes, at rest, no overlap |
| Pile of 50 pieces / 50 convex hulls | 288 / 434 | 297 / 458 | yes |
| Breaking wall, 3 seeds | 588 to 676 | 947 to 962 | yes, 192 to 209 bonds broken, within 2 |
| Tall stack / block on rubble / chain | 186 / 238 / 242 | 247 / 301 / 336 | yes, the same steps not converged (0 / 2 / 0) |
| Concrete tube, 40 pieces (42 bodies with the slope and post), 300 kPa glue | 3539 | 4229 | yes, 109 and 108 of 114 bonds broken, both at the post (frame 9) |

Before 2026-12-20 the conjugate-gradient solver accepted a step it could not finish, and on the tube that snapped 82 bonds five
frames early, on the slope; such a step is now solved again from its start with a 100 times tighter inner solve.

On the scenes in the table Newton is faster, so it stays the default. On a pile of 200 convex hulls conjugate
gradients was already faster (695 against 830 ms a step, `results/2026-12-21_phase4_large_piles/`), and beyond that the dense matrix
is what fails: 7.8 s a step at 500 pieces against 1.9 s, and no finished run at 1000 pieces in 2 h (2026-12-20, before the friction
switch and the restart). With both, a 1000-piece pile took 1.27 s a step, every step solved.

### Speed

RODEO's time goes mostly to launching many small GPU calls from Python, not to arithmetic. Since 2026-12-24 the contact terms run
as a few Warp kernels (`rodeo/contact/pair_kernels.py`), which about halves the time of a step. Single steps from the same saved
states, laptop RTX 4000 Ada, 3 alternating runs (`results/2026-12-24_phase4_contact_kernels/`); the wall is the whole shot through
the Houdini bridge (`results/2026-12-24_phase4_contact_kernels_wall/`):

| Scene | Before, ms/step | After, ms/step | Faster |
|---|---|---|---|
| Pile of 50 hulls, Newton / conjugate gradients | 797 / 861 | 403 / 423 | 2.0 / 2.0 times |
| Pile of 1000 hulls, conjugate gradients | 2462 | 1339 | 1.8 times |
| Scaffold packed into a ball (165 parts), conjugate gradients | 11154 | 5523 | 2.0 times |
| Glued wall, whole shot, Newton | 722 | 323 | 2.2 times, the same 79 bonds broken |

**Every other time in this file was measured before that change.** The results are the same: on the piles the end states agree to 3 µm.
A step of the packed scaffold has more than one valid end state, and code from before and after reaches both (`EXPERIMENTS.md`, 2026-12-24).

### The network: a negative result

20 network iterations, then up to 10 iterations of the classical finisher (the *hybrid*). On a 50-piece pile it does not pay: over 20
seeds of a 50-piece pile it takes 1.50 times as long as Newton, slower every time, and leaves 431 of 4800 steps not fully converged
against none (RTX 4070 Ti SUPER, 2026-12-20). Until that day it looked like a gain (0.69 of Newton's time); Newton has since become 2.1
times faster on that scene, and the hybrid has not. On the 20-box stack it takes twice as long as Newton. On piles of 200 to 1000 pieces, made to solve every step, it is 1.1 to 1.4
times slower than the classical solver without the dense matrix (`EXPERIMENTS.md`, 2026-12-20). That solver is also what scales:
500 pieces in 1.9 s per step against 7.8 s for Newton's dense factorisation, and 1000 pieces in 2.7 s, every step solved. Alone, 20 iterations leave the stack creeping and do not converge on a 500-piece pile.

### Against Houdini's Bullet

Same scene files in both solvers, RTX 4070 Ti SUPER and i9-14900K, one run each, RODEO with the Newton
solver of 2026-12-20 (`results/2026-12-20_phase4_newton_friction/hard/`; Bullet from `results/2026-12-19_phase4_hard_contacts/`):

| Scene | RODEO | Bullet, set up for the scene | Solve time, RODEO / Bullet |
|---|---|---|---|
| Stack of 20 boxes | stands, no overlap | stands, under 0.1 mm overlap | 88 s / 11 s |
| 585 kg block on 40 rubble pieces | no overlap, nothing thrown | up to 1.1 mm overlap, 1 piece thrown over 1 m (40 substeps) | 80 s / 27 s |
| Chain, end ring 100 times as dense | holds, no overlap | holds, up to 0.5 mm overlap (rings cut into convex segments) | 83 s / 33 s |

RODEO left 0, 1 and 0 steps not fully converged. Before the changes of that day the chain took 2227 s (other jobs
ran beside it). What each change does on the other scenes: `EXPERIMENTS.md`, 2026-12-20.

With its default settings Bullet fails all three. On a glued wall, RODEO's broken-bond count falls steadily with glue strength
and Bullet's does not; a finely set Bullet overlaps as little as RODEO on the pieces shown.

The concrete tube (40 glued pieces, 8 m/s into a post; `results/2026-12-21_phase4_tube_post/`, 30 frames; RODEO on the
RTX 4070 Ti SUPER with 3 MPa glue before, 30 MPa after (3 and 0 of 114 bonds broken); Bullet with glue that never breaks):

| | Speed after the hit, m/s | Travel | Solve time |
|---|---|---|---|
| RODEO before 2026-12-21 | 4.5, then 0: stops dead | 2.97 m | 370 s (2467 ms/step) |
| RODEO, glued pairs skipped, Contact Strength 100 | 4.7 → 2.3 → 3.4 | 4.90 m | 89 s (591 ms/step) |
| Bullet, default / best | 3.7 → 1.1 → 4.4 / 3.9 → 3.4 → 5.5 | 3.85 / 5.78 m | 0.7 s / 4.7 s (laptop CPU) |

The dead stop was a solver failure, not physics: under the impact the contact with the post was pressed flat, and the
truncation that keeps pieces apart then allows no move towards it. RODEO's tube spins 6 to 7 rad/s after the hit, Bullet's 10 to 11.

Large piles of random convex hulls, 2 s (`results/2026-12-21_phase4_large_piles/`; RODEO with conjugate gradients on the RTX 4070
Ti SUPER, Bullet on the laptop's CPU):

| Pieces | RODEO | Bullet default | Bullet best (20 substeps, 200 iterations) |
|---|---|---|---|
| 200 | 167 s, no overlap | 2.0 s, up to 17 mm overlap, 24 mm into the ground | 44 s, up to 1.4 mm overlap |
| 1000 | 305 s, no overlap, nothing thrown | 5.4 s, up to 21 mm overlap, 31 mm into the ground | 190 s, up to 2.5 mm overlap, 3 pieces thrown over 1 m |

### The 20-box stack, solver by solver

The scene every candidate was first judged on, in Phase 1. All runs: 10 cm boxes of 1 kg, friction 0.6,
2 s of simulation, RTX 4000 Ada Laptop GPU (12 GB).

| Solver | Iterations per step | Result |
|---|---|---|
| Projected Newton (this repo, reference) | 4.2 on average | At rest. Relative residual 4e-8, top box drifts 0.6 mm, no penetration. |
| Block descent, VBD-style (this repo) | 50 (the cap) | At rest but not converged: residual 8.5e-3. Load travels one body per sweep. |
| NeDO's cloth network, zero-shot through a 4-node mapping | 30 | Never converges: residual 4e-2 to 1. Kept apart only by truncation. |
| NeDORigid, the NeDO authors' experimental rigid checkpoint (in Newton) | 20 to 60 | Never rests: the top box slides 44 to 185 mm in 2 s, differently on each run. Thrown apart at 10 iterations. |
| Newton's `SolverVBD` (AVBD), tuned, Newton 1.8 | 10 to 100 | Collapses at steps of 1/120 and 1/300 s. At 1/600 to 1/2400 s it creeps at 0.1 to 0.3 m/s. |
| The same on Newton 1.9 (rerun 2026-12-22) | 10 to 30 | Stands in 15 of 16 runs, the top box drifting 0.3 to 34 mm, but never rests: the fastest box still moves at 2 to 68 cm/s. |

These rows are **not** a speed comparison, and the residuals are comparable in trend only. The first three
solvers minimize this repository's energy (NeDO's vertex contact projected onto bodies, in float64, with Python
overhead: 0.25 to 3 s per step). The last two run inside Newton on Newton's own contact model at about 0.2 to 6 ms
per step. What the table does show is that no existing fast solver tried in Phase 1 brings a deep stack to rest (Newton 1.9's AVBD keeps it standing). (Houdini's
Bullet, tried later, does hold 20 boxes once its substeps and padding are set for it.)

Other findings, each with numbers in the lab log ([EXPERIMENTS.md](EXPERIMENTS.md)):

- NeDO's truncation (DAT) does keep bodies apart. Early "intersections" were surfaces pressed to exactly zero gap.
- NeDO's contact energy needed two changes before a second-order solver would converge on it: lagged friction
  and an edge-edge mollifier. With both, Newton's method reaches 1e-9 to 1e-10 on the stacks.
- NeDORigid handles a 5-box stack and a 6-row wall well, and lets rubble pieces overlap by up to 21 mm. Its graph
  has no edges between free bodies in contact.
- Newton 1.8's AVBD rests a 5-box stack, and the wall at steps of 1/300 s. No setting tried holds 20 boxes, on a
  stack written directly against Newton as well as on this repository's scenes. Newton 1.9, same settings and laptop:
  20 boxes stand in nearly every run, on both, but keep bouncing at centimetres a second; 10 boxes rest.

## Layout

```
rodeo/
  abd/          rest moments, mass matrix, inertia / gravity / orthogonality energies
  contact/      NeDO vertex contact projected onto bodies (Warp kernels, PyTorch reference), body-level truncation
  constraints/  glue, springs, hard and soft constraints, joints, gears, breaking and switching, animated bodies
  solvers/      projected Newton, block descent (with a conjugate-gradient inner solve), the body network as a solver,
                NeDO tet wrapper, time stepping
  nn/           the body network, and the 4-node mapping that feeds bodies to NeDO's pretrained network
  train/        unsupervised training of the body network
  scenes/       boxes, stacks, walls, Voronoi and convex-hull piles, fractured scenes, random training worlds, tet meshes
  io/           npz export, scene files from Houdini, glTF, mp4 rendering
  metrics.py    residual, penetration depth, rigidity drift, creep, stack drift
configs/        one YAML per experiment
experiments/    one thin script per experiment
results/        <date>_<name>/ with metrics.json, summary tables and plots (videos, npz and weights are not tracked)
tests/          unit tests and finite-difference gradient checks
tools/wsl/      wrappers that run scripts in the right environment
tools/houdini/  the solver node, its bridge to the solver, the Bullet comparison, rollout loader
tools/blender/  importer: one object per piece, video, animated glTF
tools/godot/    viewer project for the glTF
tools/dcc/      batch scripts and notes for the three applications
third_party/nedo   NeDO, as a git submodule (never edited)
```

## Running it

Everything runs in WSL2 Ubuntu 24.04 on an NVIDIA GPU.

```bash
git clone --recurse-submodules <this repository>
```

**Main environment.** A conda environment at `~/envs/nedo`, created from `third_party/nedo/environment.yml`,
plus `gcc` and `gxx` from conda-forge, `pyvista`, `imageio-ffmpeg`, `tetgen` and `pytest`. NeDO's example meshes
go in `third_party/nedo-examples/` (link in NeDO's README) and its checkpoint comes with the submodule.

```bash
tools/wsl/py.sh -m pytest                        # unit tests and gradient checks
tools/wsl/phase1_reference.sh                    # reference benchmark: 7 scenes x 5 solvers
tools/wsl/phase1_reference.sh --scenes stack20 --solvers newton,block
tools/wsl/py.sh experiments/phase3_glue.py       # breaking wall and springs
tools/wsl/py.sh experiments/phase4_hard_contacts.py --only rodeo    # stack, loaded rubble, chain (--hython <path> adds Bullet)
```

`--deterministic` (glue, reference and Houdini scripts) makes repeated runs bit-identical on one machine. Without it, chaotic
scenes such as the breaking wall differ between runs of the same seed.

**Houdini.** Build the node once and install it; it solves in WSL on this computer or on another one over SSH. See
[tools/houdini/README.md](tools/houdini/README.md).

```bash
hython tools/houdini/build_hda.py
```

**Newton environment.** A second, separate environment holds the NeDO authors' rigid branch of Newton
(newton-neural pull request 8, pinned to one commit). It is only needed for the NeDORigid and AVBD comparisons.

```bash
tools/wsl/setup_newton_neural.sh
tools/wsl/nn_py.sh experiments/phase1_nedo_rigid.py          # NeDORigid on the benchmark scenes
tools/wsl/nn_py.sh experiments/phase1_avbd_tune.py --stage final --timing
tools/wsl/nn_py.sh experiments/phase1_avbd_minimal_stack.py  # AVBD on a stack written against Newton only
```

The AVBD rerun on Newton 1.9 has its own environment (no torch, no NeDORigid). Its runs are saved as npz, but the
renderer needs torch: make the videos afterwards in the main environment with `rodeo.io.render.render_npz`.

```bash
tools/wsl/setup_newton19.sh
tools/wsl/n19_py.sh experiments/phase1_avbd_tune.py --config configs/phase1_avbd_newton19.yaml --stage final --timing --videos
tools/wsl/n19_py.sh experiments/phase1_avbd_minimal_stack.py --config configs/phase1_avbd_newton19.yaml
```

From Windows, prefix with `wsl -d Ubuntu -- bash /mnt/c/<checkout>/`.

## Documents

- [HANDOFF.md](HANDOFF.md): the spec. Goal, design, phases and acceptance criteria.
- [EXPERIMENTS.md](EXPERIMENTS.md): the append-only lab log. Every number above comes from an entry there.
- [IDEAS.md](IDEAS.md): parked ideas.
- [tools/houdini/README.md](tools/houdini/README.md): the Houdini node, its inputs and parameters, and loading a rollout.
- [tools/dcc/README.md](tools/dcc/README.md): rollouts in Houdini, Blender and Godot, and what to watch for.
- [tools/site/README.md](tools/site/README.md): the docs site with every shot, result and lab entry.

## References

- NeDO, the Neural Deformable Optimizer: [project page](https://zhoujingyu.com/nedo/),
  [code](https://github.com/zhojyu/nedo).
- Lan et al. 2022, *Affine Body Dynamics: Fast, Stable & Intersection-free Simulation of Stiff Materials*.
- Chen et al. 2024, *Vertex Block Descent*.
- Giles et al. 2025, *Augmented Vertex Block Descent*.
- [NVIDIA Warp](https://github.com/NVIDIA/warp) and [Newton](https://github.com/newton-physics/newton).

## License

MIT, see [LICENSE](LICENSE). NeDO (in `third_party/nedo`, unmodified) is Apache 2.0, and the parts of
`rodeo/contact/` built on its formulas stay under its terms; see [NOTICE](NOTICE).
