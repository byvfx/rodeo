# Phase 3 boundary report — fracture and the Bullet constraint set

2026-12-14 · branch `phase3-constraints` at `b19185d` · PR 4 open, not merged · full test suite 145 passed.
All numbers are from `EXPERIMENTS.md` (entries 2026-12-12 to 2026-12-14); nothing was rerun for this report.
GPU RTX 4000 Ada Laptop 12 GB, dt 1/120, contact stiffness 1e6, seed 0, one run per row.

## Verdict

The handoff's exit for Phase 3, "plausible breaks with zero intersections", is met with the reference solver
(Newton) on the three named tests. Every constraint type of both tiers has an energy with derivative checks
and tests. The publication standard set on 2026-12-11 is **not** met yet: no Houdini comparison, one seed,
run-to-run variation not quantified. The network helps on resting piles and stacks, not on breaking or on
small jointed mechanisms.

## 1. The handoff's three tests (Newton, 240 steps, zero penetration in every run)

| test | bodies · triangles · bonds | breakable: ms/step · iterations · residual | bonds broken | unbreakable control |
|---|---|---|---|---|
| Wall hit by a ball | 61 · 31,050 · 225 | 2214 · 31.3 · 9.0e-7 | 212, first at step 5 | 331 · 7.3 · 2.0e-8, 0 broken |
| Glass dropped on the floor | 50 pieces · 90 | 427 · 6.1 · 2.2e-8 | 22, from the impact step | 133 · 1.6 · 8.1e-7, 0 broken |
| Slab under a heavy weight (125 kg) | 40 pieces + 2 supports + box · 109 | 510 · 7.6 · 2.4e-7 | 35, first at step 6 | 123 · 2.1 · 4.0e-8, 0 broken (12.5 kg) |

"Plausible" is judged by eye. Strengths were tuned by hand on short scans, not taken from a material. The
glass is 50 large convex pieces, not a Voronoi shatter.

## 2. Constraint coverage against the handoff list

| item | state | where |
|---|---|---|
| Glue: strength (force and torque) | done | `constraints/anchor.py`, wall/glass/slab |
| Glue: half-life, propagation | **not built** | |
| Hard | done (stiff penalty, not exact; 0.02–0.04 mm error) | hard chain, beam |
| Spring: strength, rest length, damping | done | spring rig |
| Soft: frequency, damping ratio, angular, plasticity | done; plasticity rule is our own, unchecked against Houdini | soft beam |
| Cone twist: swing and twist limits, soft limits, motor | done | cone chain |
| Slider: range, max rotation | done | slider rig |
| `position` / `rotation` / `all` | done (`types.kind`) | |
| Tier 2: ball, hinge, six-axis, two spring variants, fixed, universal, hinge2 | done, as presets of one joint | joint gallery |
| Tier 2: gear | done, as a step energy | gear train |
| Breaking between steps; successor constraint (`next_constraint_*`) | done for glue, joints, gears | breaking beam |
| Feedback force, distance, torque, angle | done | |
| Feedback `impact`; impact break rule | **not built** | |
| Houdini attribute names in and out, `broken` group | **not built** (Phase 4 input/output) | |
| Animated bodies; released body keeps its velocity | **not built** (bodies are static or simulated) | |
| Network sees constraints; retrained | done (`glue5`); joint inputs tried (`joint6`), no gain | |

Not mapped by design: Bullet's ERP, CFM, softness, bias, bounce at limits, motor maximum force.

## 3. Solvers (ms/step · iterations · median residual)

| scene | Newton | CG block descent | network alone (`glue5`, 20) | hybrid (20 + finisher ≤10) |
|---|---|---|---|---|
| stack of 20 | 459 · 3.8 · 5.8e-7 | | 304 · 20 · 1.2e-3 | 462 · 23.2 · 2.7e-7 |
| pile of 50 | 804 · 19.1 · 3.6e-8 | | 386 · 20 · 1.6e-2 | 464 · 23.7 · 1.7e-7 |
| glued wall, holding | 331 · 7.3 · 2.0e-8 | 606 · 8.0 · 5.0e-7 | 571 · 20 · 2.4e-2 | 822 · 23.5 · 1.7e-7 |
| glued wall, breaking | 2214 · 31.3 · 9.0e-7 (212 broken) | 4973 · 42.6 · 2.1e-6 (210) | 928 · 20 · 1.6 (196) | 2067 · 28.0 · 1.2e-2 (221); to convergence 3314 · 42.7 · 5.1e-7 (204) |
| joint gallery | 462 · 7.7 · 2.5e-8 | 476 · 7.6 · 2.5e-8 | 1198 · 20 · 2.7 | 1611 · 25.8 · 1.5e-8 |
| cone chain, colliding | 3192 · 15.9 · 2.6e-6 | 4084 · 18.9 · 4.9e-6 | 1275 · 20 · 4.9 | 3084 · 29.5 · 5.2e-3 |

- The hybrid wins only on the pile (464 against 804 ms at the same residual). It ties on the stack.
- On the breaking wall Newton is the fastest solver that converges; the network start saves the finisher
  nothing, and the network alone breaks a different number of bonds.
- On small scenes 20 network iterations cost more than a whole Newton step.
- No glued or jointed scene of hundreds of bodies has been run, which is where the hybrid should pay.

## 4. Gaps against the publication standard (handoff, 2026-12-11)

1. **Houdini A/B**: no constraint type has been run in Houdini's Bullet on the same input. Needs the owner's
   scenes in `assets/<name>/`.
2. **Seeds**: every row is one run at seed 0.
3. **Run-to-run variation**: not fixed and not quantified. Seen: Newton broke 182 and then 189 bonds on the
   same wall settings; the cone chain differs by 9–33 mm at 2 s between solver options.
4. **Stale numbers**: the wall-holding, spring, stack and pile rows predate the corrected breaking torque
   (no bonds break in them, so they should not move; not rerun). Timings across entries were taken in
   different sessions without controlling machine load.
5. Open technical items: fast jointed bodies that collide with each other are slow (cone chain 2–3 s per
   step); the enlarged contact search (`query_growth`) is 30× slower on the dense wall and must stay off
   there; joint derivatives cost a fixed 10–18 ms per call; hard stops do not bounce.

## 5. Videos

- `results/2026-12-13_phase3_glue_torque/wall_break/newton.mp4`
- `results/2026-12-14_phase3_handoff/glass_drop/newton.mp4`, `slab_break/newton.mp4`
- `results/2026-12-14_phase3_switch/snap/newton.mp4`
- `results/2026-12-13_phase3_joints6/gallery/newton.mp4`, `gears/newton.mp4`
- `results/2026-12-13_phase3_joints/cone_hard/newton.mp4`, `sliders/newton.mp4`
- `results/2026-12-13_phase3_hard_soft/beam_plastic/newton.mp4`

## 6. Decision for the owner

Phase 3's own exit is met. What remains is either Phase 4 work in disguise (Houdini attributes, the A/B) or
publication hardening (seeds, variation, half-life, propagation, impact, animated bodies).
Recommendation: close Phase 3 as "reference solver complete, publication standard open", start Phase 4, and
do the Houdini A/B there, since it needs the SOP's reading and writing of constraint networks anyway.

## 7. Addendum, same day: pieces built after this report

Glue impact strength with half-life and propagation, the `impact` feedback, and animated bodies with release
are now built (EXPERIMENTS.md, "Glue impact rule (half-life, propagation) and animated bodies"). Still open from
section 2: Houdini attribute names. Still open from section 4: the Houdini A/B. Seeds and run-to-run variation are now measured: see `results/2026-12-14_phase3_variation/summary.md` (wall: 209 ± 4 bonds over repeats, 203 ± 11 over seeds; slab: 44 ± 6 over seeds; glass and slab repeat exactly; hybrid less repeatable than Newton).
