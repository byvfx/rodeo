# Review guidance for this repository

RODEO is research code for a classical rigid-body and fracture solver built on NeDO's contact model (the learned
optimizer the spec set out to build is written up as a negative result). `HANDOFF.md` is the spec,
`EXPERIMENTS.md` the append-only lab log, `CLAUDE.md` the short working rules. When reviewing a pull request,
check these first:

- `third_party/nedo` is a git submodule and must never be edited. Wrappers and patches belong in `rodeo/`.
- Every experiment has a config in `configs/`, a thin script in `experiments/`, outputs under
  `results/<YYYY-MM-DD>_<name>/` and an entry in `EXPERIMENTS.md`. Earlier log entries are not rewritten; a
  wrong one gets a dated correction entry.
- A new or changed energy needs a finite-difference gradient check in `tests/` before anything builds on it.
- Seeds are fixed and come from the config. Results record GPU, dt, iterations, body and triangle counts.
- The README and the README of the folder a change touches describe the code as it is after the change.
- A before/after claim compares the same scene, settings and machine, with several seeds where a scene is chaotic (the
  breaking wall is). "Converged" needs the residual or `steps_not_converged`, not only a run that completed.
- Numbers quoted in `README.md` or `EXPERIMENTS.md` should match the `metrics.json` and `summary.md` files in
  the same pull request. Flag any that do not.
- Per-vertex and per-body work runs in Warp kernels; PyTorch is for the network. Body math in batched float64
  torch is an accepted exception (see the Phase 1.1 lab entry).
- Success metrics (`rodeo/metrics.py`, HANDOFF §5) and the body representation do not change without the
  owner's say-so. Flag any change to either.

Physics correctness matters more than style here: sign and frame conventions (the scenes are y-up, row versus
column vectors in the Houdini export), units, and whether a comparison between solvers is like for like.
