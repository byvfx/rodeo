# RODEO: Rigid-body Optimizer for Destruction, Extending NeDO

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
- GPU: RTX 4000 Ada Laptop, 12 GB (not the 8 GB A4000 the handoff assumed).
