# RODEO: Rigid-body Optimizer for Destruction, Extending NeDO

"Extending NeDO" means NeDO's contact model (detection, friction, truncation) carried over to affine rigid bodies. The solver is
classical; NeDO's learned optimizer did not carry over and is written up as a negative result.

(Formerly RBD-NeDO. Python package: `rodeo/`. The checkout folder may still be named `rbd-nedo`; scripts in `tools/wsl/` locate the repo themselves.)

Read `HANDOFF.md` first: it is the spec (goal, design, phases, acceptance criteria).
`EXPERIMENTS.md` is the append-only lab log: read the latest entries before starting work.

## Working rules (short form of HANDOFF §9)
- Never edit `third_party/nedo` (git submodule). Wrappers/patches live in `rodeo/`.
- Every experiment: config in `configs/`, thin script in `experiments/`, outputs in `results/<YYYY-MM-DD>_<name>/`
  (metrics.json + plots + mp4), and a 3–5 line entry in `EXPERIMENTS.md`.
- Finite-difference gradient checks + unit tests before building on any energy.
- Deterministic seeds. Log GPU, dt, iterations, body/tri counts with every result.
- Stop at phase boundaries and at the Phase 2 gate; report a table + videos.
- Ask before heavy deps, changing the body representation, or changing success metrics.
- Small commits, no push unless asked.
- Warp kernels for per-vertex/per-body work; PyTorch only for the network; zero-copy wp.to_torch/wp.from_torch.

## Environment
- Research runs in WSL2 Ubuntu 24.04: conda env at `~/envs/nedo` (from `third_party/nedo/environment.yml`).
  Run through the wrapper, which finds the repo and sets up the env. Example:
  `wsl -d Ubuntu -- bash /mnt/c/<checkout>/tools/wsl/py.sh experiments/<script>.py`
- Example meshes: `third_party/nedo-examples/` (gitignored, from the README's Dropbox link).
- GPU: RTX 4000 Ada Laptop, 12 GB (not the 8 GB A4000 the handoff assumed). Say which machine a number comes from: some
  runs since 2026-12-17 are from a second computer (RTX 4070 Ti SUPER).
- Houdini: the solver stays in WSL, `tools/houdini/` talks to it (see its README).

## Documentation
- The results may be written up. A change that alters a result or how something is used updates `README.md` and the README of
  its folder in the same commit. `EXPERIMENTS.md` is append-only: a wrong entry gets a dated correction.
- A before/after claim needs both runs on the same scene and machine, from a config in `configs/`.
