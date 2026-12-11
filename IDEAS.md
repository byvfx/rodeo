# Parked ideas (not scheduled)

## JEPA rigid-body world model (fork, after the main RBD-NeDO phases) · noted 2026-12-10

- An action-conditioned JEPA that predicts next-step latents, conditioned on impulses or initial conditions:
  a learned RBD world model.
- Data: Houdini generates unlimited RBD sims (renders or point/state tensors). Ground truth comes free, so
  you can probe whether the latent space encodes contacts and fracture. This project's metrics
  (`rbdnedo/metrics.py`) and the Houdini export/loader from Phase 1 carry over.
- Hardware: RTX 3060 → ViT-L in fp16, ~16–32 frames, skip the ViT-g/G (1B) variants. Maxwell Titan X →
  fp32, smaller batches.
- Reading: https://github.com/AbdelStark/awesome-jepa (lightweight energy-based JEPA library,
  time-series variants).

## Rename the project to RODEO (decided 2026-12-11; done 2026-12-11 after Phase 1, except the checkout folder)

Owner wants the repo renamed **rodeo**, preferred expansion: *Rigid-body Optimizer for Destruction,
Extending NeDO*. Touches: Python package `rbdnedo/`, `pyproject.toml`, `/mnt/c/rbd-nedo` paths in
`tools/wsl/*.sh` and `CLAUDE.md`, the repo folder itself, result folder names stay as they are.
Unchecked: whether `rodeo` is free on PyPI/GitHub (an older Python IDE used the name), so a published
package may need `rbd-rodeo` or similar.
