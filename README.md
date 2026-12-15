# RODEO

**R**igid-body **O**ptimizer for **D**estruction, **E**xtending Ne**DO**.

[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20RODEO-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/byvfx)

Research code towards a *learned* iterative solver for rigid bodies and fracture. The idea: take
[NeDO](https://zhoujingyu.com/nedo/), a learned optimizer for cloth and soft bodies, and move it from one node
per vertex to one node per rigid body, using Affine Body Dynamics (12 degrees of freedom per body). The first
consumer is meant to be a Houdini solver SOP for destruction shots.

> **Status: work in progress.** The classical core, the reference solvers and the benchmark exist and are
> tested. The learned body network does not exist yet. There is no learned rigid solver in this repository.

![Final frames of four benchmark scenes](docs/reference_scenes.png)

*Four of the benchmark scenes after 2 s, solved by this repository's projected Newton reference solver: a 20-box
stack, a 39-brick wall, 50 Voronoi chunks and 50 random convex hulls.*

## What "success" means

From the spec ([HANDOFF.md](HANDOFF.md)), the learned solver has to:

- settle a 20-box stack and a 500-piece rubble pile with no jitter or creep in 20 iterations or fewer;
- leave zero intersections per frame;
- reach a lower residual per millisecond than an AVBD-style block-descent baseline.

## Where it stands

| Phase | Content | State |
|---|---|---|
| 0 | NeDO unchanged on stiff tetrahedral "rigid" bodies | Done. Not viable: wobbly when soft, bouncy when stiff, and the 20-stack never holds. |
| 1 | Affine-body core, contact, reference solvers, scenes, export, benchmark | Done. Rollouts are checked inside Houdini, Blender and Godot. |
| 2 | Trained body network with contact and glue edges | Not started. This is the go/no-go gate. |
| 3 | Voronoi pre-fracture with breakable glue | Not started. |
| 4 | Houdini solver SOP | Not started. |

### The 20-box stack, solver by solver

The 20-stack is the scene every candidate has been judged on so far. All runs: 10 cm boxes of 1 kg, friction 0.6,
2 s of simulation, RTX 4000 Ada Laptop GPU (12 GB).

| Solver | Iterations per step | Result |
|---|---|---|
| Projected Newton (this repo, reference) | 4.2 on average | At rest. Relative residual 4e-8, top box drifts 0.6 mm, no penetration. |
| Block descent, VBD-style (this repo) | 50 (the cap) | At rest but not converged: residual 8.5e-3. Load travels one body per sweep. |
| NeDO's cloth network, zero-shot through a 4-node mapping | 30 | Never converges: residual 4e-2 to 1. Kept apart only by truncation. |
| NeDORigid, the NeDO authors' experimental rigid checkpoint (in Newton) | 20 to 60 | Never rests: the top box slides 44 to 185 mm in 2 s, differently on each run. Thrown apart at 10 iterations. |
| Newton's `SolverVBD` (AVBD), tuned | 10 to 100 | Collapses at steps of 1/120 and 1/300 s. At 1/600 to 1/2400 s it creeps at 0.1 to 0.3 m/s. |

These rows are **not** a speed comparison, and the residuals are comparable in trend only. The first three
solvers minimize this repository's energy (NeDO's vertex contact projected onto bodies, in float64, with Python
overhead: 0.25 to 3 s per step). The last two run inside Newton on Newton's own contact model at about 0.2 to 6 ms
per step. What the table does show is that no existing fast solver tried here brings a deep stack to rest, which
is the gap the Phase 2 network has to close.

Other findings, each with numbers in the lab log ([EXPERIMENTS.md](EXPERIMENTS.md)):

- NeDO's truncation (DAT) does keep bodies apart. Early "intersections" were surfaces pressed to exactly zero gap.
- NeDO's contact energy needed two changes before a second-order solver would converge on it: lagged friction
  and an edge-edge mollifier. With both, Newton's method reaches 1e-9 to 1e-10 on the stacks.
- NeDORigid handles a 5-box stack and a 6-row wall well, and lets rubble pieces overlap by up to 21 mm. Its graph
  has no edges between free bodies in contact.
- Newton's AVBD rests a 5-box stack, and the wall at steps of 1/300 s. No setting tried holds 20 boxes, on a
  stack written directly against Newton as well as on this repository's scenes.

## Layout

```
rodeo/
  abd/        rest moments, mass matrix, inertia / gravity / orthogonality energies
  contact/    NeDO vertex contact projected onto bodies, pair geometry, body-level truncation
  solvers/    projected Newton, block descent, NeDO tet wrapper, time stepping
  nn/         4-node mapping that feeds bodies to NeDO's pretrained network
  scenes/     boxes, stacks, walls, Voronoi and convex-hull piles, tet meshes
  io/         npz export and mp4 rendering
  metrics.py  residual, penetration depth, rigidity drift, creep, stack drift
configs/      one YAML per experiment
experiments/  one thin script per experiment
results/      <date>_<name>/ with metrics.json, summary tables and plots (videos and npz are not tracked)
tests/        unit tests and finite-difference gradient checks
tools/wsl/    wrappers that run scripts in the right environment
tools/houdini/ Python SOP scripts that load an exported rollout onto packed primitives
tools/blender/ importer: one object per piece, video, animated glTF
tools/godot/   viewer project for the glTF
tools/dcc/     batch scripts and notes for the three applications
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
```

**Newton environment.** A second, separate environment holds the NeDO authors' rigid branch of Newton
(newton-neural pull request 8, pinned to one commit). It is only needed for the NeDORigid and AVBD comparisons.

```bash
tools/wsl/setup_newton_neural.sh
tools/wsl/nn_py.sh experiments/phase1_nedo_rigid.py          # NeDORigid on the benchmark scenes
tools/wsl/nn_py.sh experiments/phase1_avbd_tune.py --stage final --timing
tools/wsl/nn_py.sh experiments/phase1_avbd_minimal_stack.py  # AVBD on a stack written against Newton only
```

From Windows, prefix with `wsl -d Ubuntu -- bash /mnt/c/<checkout>/`.

## Documents

- [HANDOFF.md](HANDOFF.md): the spec. Goal, design, phases and acceptance criteria.
- [EXPERIMENTS.md](EXPERIMENTS.md): the append-only lab log. Every number above comes from an entry there.
- [IDEAS.md](IDEAS.md): parked ideas.
- [tools/houdini/README.md](tools/houdini/README.md): loading a rollout in Houdini.
- [tools/dcc/README.md](tools/dcc/README.md): rollouts in Houdini, Blender and Godot, and what to watch for.

## References

- NeDO, the Neural Deformable Optimizer: [project page](https://zhoujingyu.com/nedo/),
  [code](https://github.com/zhojyu/nedo).
- Lan et al. 2022, *Affine Body Dynamics: Fast, Stable & Intersection-free Simulation of Stiff Materials*.
- Chen et al. 2024, *Vertex Block Descent*.
- Giles et al. 2025, *Augmented Vertex Block Descent*.
- [NVIDIA Warp](https://github.com/NVIDIA/warp) and [Newton](https://github.com/newton-physics/newton).
