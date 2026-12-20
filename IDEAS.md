# Parked ideas (not scheduled)

## JEPA rigid-body world model (fork, after the main RBD-NeDO phases) · noted 2026-12-10

- An action-conditioned JEPA that predicts next-step latents, conditioned on impulses or initial conditions:
  a learned RBD world model.
- Data: Houdini generates unlimited RBD sims (renders or point/state tensors). Ground truth comes free, so
  you can probe whether the latent space encodes contacts and fracture. This project's metrics
  (`rodeo/metrics.py`) and the Houdini export/loader from Phase 1 carry over.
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

## Spring and cone joints alongside glue (Phase 3 extension) · noted 2026-12-11

Owner's suggestion while Phase 2 was training: besides breakable glue, support spring joints and cone
(cone-twist) joints.

- Spring: the glue energy with a rest length, optional damping and no break rule; nearly free once glue
  exists (glue is a zero-rest-length spring that can break).
- Cone: a stiff pin at the anchor plus a one-sided penalty on the angle between the two bodies' joint axes
  beyond the cone angle, optionally a twist limit. Body axes are rows of A in ABD, so the angle is cheap.
  A new energy: gradient, Hessian, finite-difference checks and unit tests first, as for every energy.
- Why it fits: Houdini's Bullet constraint networks use the same types (glue, soft, cone twist), so the
  Phase 4 SOP could read them from one constraint network and the A/B against Bullet covers them. The
  usual destruction use is glue that turns into a soft or cone constraint when it breaks (rebar holding
  concrete), plus hinged or hanging props.
- Cost: the reference solvers take new energies directly; the body network would need joints as a second
  edge type and retraining with jointed scenes.
- Decided 2026-12-11: in scope, with the rest of the Bullet constraint set; see HANDOFF Phase 3.
- Done 2026-12-13: springs, cone twist and the other joints run in the reference solvers (`rodeo/constraints/`). Joint
  inputs for the network were tried on 2026-12-14 and did not help. The Houdini bridge reads only glue so far.

## State switching for constraints and bodies (Phase 3/4) · noted 2026-12-11

Owner's question: how constraints and pieces change state (glue → spring or cone, animated → simulated).

- Rule: every state change happens between time steps, never during a solve (the handoff's rule for
  breaking glue, applied to everything), so the energy is fixed while a step iterates.
- Constraints: a type and parameters per constraint; a rule evaluated after each step (strain, estimated
  impulse, a trigger) sets the next type. On a switch the new constraint takes its rest configuration from
  the current pose, so the energy does not jump.
- Bodies: static, animated (pose prescribed per step, a moving obstacle) or simulated. An animated body
  that is released keeps the velocity of its animation. `bodies.static` exists; animated does not yet.
- Houdini: `active` / `animated` point attributes and the constraint network's type attribute carry the
  same information, so the Phase 4 SOP can read and write them.
- Possible addition of our own: a damage value per glue bond that lowers its stiffness as strain
  accumulates (updated between steps) instead of a single break, for progressive cracking.
- Network: the state enters as body flags and edge types; bodies whose state changed get their optimizer
  history reset (`BodyGNNSolver.reset(bodies)` exists).
- Decided 2026-12-11: in scope (HANDOFF Phase 3). The damage model stays optional.
- Done 2026-12-14: switching when a constraint breaks (`rodeo/constraints/switch.py`) and animated bodies that are
  released (`animation.py`). Not done: the damage model, and reading either from Houdini.
