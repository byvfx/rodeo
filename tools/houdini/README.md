# RODEO in Houdini

- [The RODEO Solver node](#the-rodeo-solver-node): solve packed, glued pieces from Houdini.
- [Behind the node: the bridge](#behind-the-node-the-bridge): file formats, inputs, settings, differences from Bullet.
- [Comparing with Bullet](#comparing-with-bullet): the same scene file in Houdini's own solver.
- [Loading a rollout](#loading-a-rollout): show any simulation saved by this repository.

## The RODEO Solver node

Build the asset once (and again after changing `build_hda.py` or `rodeo_apply.py`), then install it with
Assets > Install Asset Library:

    hython tools/houdini/build_hda.py          # writes tools/houdini/otls/rodeo_solver.hda

Leave the file where it is: its Solve button runs `rodeo_node.py` from this checkout. To keep it elsewhere, set
`RODEO_REPO` to the checkout.

1. First input: packed, named pieces. Second input (optional): the constraint network. Both as described below.
2. **Start Frame** is where the inputs are read and held; **Frames** is how many to solve after it.
3. **Solve**. Houdini waits, with progress; Esc stops the solver and keeps the frames done. **Status** says what
   came out, including constraints that were not solved because they are not glue.
4. The node's output is the same packed pieces, moving. It plays from **Rollout File**, so it needs no solver.
   Changing a parameter or an input does not change the result until the next Solve.

Speed against accuracy: **Substeps** and **Max Iterations**. Breaking: **Strength** on the Glue tab.

**Solver**: *Newton* (the default) factors one dense matrix for the whole scene, which is quick up to a couple of hundred
pieces and slow beyond (7.8 s a step at 500). *Newton, Conjugate Gradients* takes the same steps without that matrix: use it for
large scenes (2.7 s a step at 1000 pieces, every step solved; `EXPERIMENTS.md`, 2026-12-20). *Network + Newton* runs the
trained network first; it is kept for comparison and is not faster than either.

**Computer** > *Another Computer (SSH)* solves elsewhere, so that this one's GPU stays free. It needs key login from
Windows' own `ssh` (test: `ssh -p <port> user@computer echo ok`) and a checkout there at the same version as this one.

`verify_node.py` uses the node as a person would and checks the result (a minute or two; `--host`, `--port` to solve elsewhere):

    hython tools/houdini/verify_node.py results/<date>_phase4_node

## Behind the node: the bridge

The solver runs in the WSL environment; Houdini sends it a scene file and reads the rollout back.

1. **`rodeo_scene.py`** (Houdini's Python; needs only `hou` and numpy): `export(pieces, constraints, path, fps)`
   writes the scene file (format: `rodeo/io/scene.py`), `solve(scene, rollout, frames=…)` runs
   `tools/houdini/solve_scene.py` in WSL and returns its metrics.
2. **`rodeo_apply.py`** on the same packed pieces then plays the rollout, as above.

Inputs. Pieces: one packed primitive per piece with a `name` (Assemble with Create Packed Geometry, or Pack by
name), in their rest pose, closed surfaces; optional point attributes `active` (0: does not move), `v`, `w`,
`density`. Constraints: two-point polylines whose points carry the `name` of the piece they hold (empty: the
world), as Connect Adjacent Pieces makes them; `constraint_name` Glue or Soft (below), optional
primitive attributes `strength` (a multiplier; negative: unbreakable) and `area`; the `broken` group is left out.

Settings: `configs/phase4_houdini.yaml`, each one overridable from `solve(settings={"glue.strength_per_area": 1e4})`.
The solver takes whole steps of 1/120 s, so the scene's frame rate must divide 120 (24, 30, 60).

Contact stiffness: one contact point pushes back with at most stiffness × radius (2000 N at the set values). Under a
heavier load the gap closes to nothing and the pieces there lock. `contact_ceiling` therefore raises the stiffness
until one point can carry that many times (2) the weight of everything that moves. The run prints the value it used, and
`steps_not_converged` in its metrics says how many steps the solver left unfinished: 0 is what you want. A hard impact needs
much more: stopping a speed v within one step takes about v / (9.81 × step time) times the weight, 100 for 8 m/s at 120 steps a
second. At 2 the concrete tube stopped dead on the post; at 100 (**Contact Strength** on the Physics tab) it rolls on, as in Bullet
(`EXPERIMENTS.md`, 2026-12-21). More costs iterations (931 against 465 ms a step on the tube).

Glued pieces: by default (**Glued Pieces Collide** off, `glued_contact: false`) two pieces held by glue that breaks before it
closes the gap between them (2 × `inset` − radius) are not checked against each other until it breaks. Checking them gives the
same result but holds a fast glued object to a few mm an iteration: the tube took 2467 ms a step that way, 465 without.
Glue that never breaks, plastic glue and springs always collide.

Force fields (config only, not on the node yet): a `field:` section with `keys` pulls every free piece toward a target that
moves with time, a capped spring per unit mass with drag (`rodeo/constraints/field.py`, keys in `field_keys.py`): `lift`
(each piece's own start raised and scattered), `point` (one centre, spread over a ball), `scale` (each piece's own start
scaled about a centre: below 1 the whole crushes in and keeps its layout; `twist` [degrees per m] wrings it about
`twist_axis`, more the higher a piece starts, and `turn` [degrees] leans the whole about `turn_axis` through the centre)
or `off`, each blended in over its `ramp`; `wraps`
lay the pieces of a cut part along a circle, so the magnet bends a tube into a band. Each piece's random numbers come from its name, so Houdini can give Bullet the same targets; with `group` (a
regex, e.g. `_s\d+`) pieces whose names differ only by it at the end share them, so the segments of a cut tube rise
together and are pulled to one point (`configs/phase4_scaffolding_magneto_bend.yaml`):
`experiments/phase4_scaffolding_hip.py` puts them on the pieces and adds a POP Wrangle with the same pull to the Bullet
solver's DOP network (the magneto shot, `configs/phase4_scaffolding_magneto.yaml`). Quote `'off'`: YAML reads it as false
(both sides take false for off).

Weld on contact (config only): a `weld:` section with `at` [s] glues every two pieces that touch at that moment, where they
touch, as they are (`rodeo/constraints/weld.py`: one bond per pair from the contacts the solver found, `area` m² each with
the glue's stiffness per area; no `strength_per_area`: they never break), so a crushed mass keeps its shape when the field
lets go. Bullet gets the same in `experiments/phase4_scaffolding_hip.py`: Connect Adjacent Pieces on the state at `at` and
a second solver from there (the crunch shot, `configs/phase4_scaffolding_crunch.yaml`).

Release at a set time (config only): a `release:` section with `at` [s] and `pieces` (a regex on piece names) switches
off every constraint between two matching pieces at that moment (with `within`, a regex such as `_s\d+`, only those
whose two names are the same with it taken off: joints inside one cut part), as if it broke, and its `next_constraint_name`
successor takes over (`rodeo.constraints.switch.Release`). The crunch belts use it to keep a wound ledger glued while
the scaffold stands and make it bend only once it is wound: no glue strength holds a ledger up and gives to the field,
whose pull bends it only about twice as hard as its own weight. Bullet gets the same in
`experiments/phase4_scaffolding_hip.py`: a solver stage that renames those constraints Soft
(`configs/phase4_scaffolding_crunch_bands.yaml`). The villain shot releases every tube's inner joints, keeps the joints
between parts strong, and deforms the scaffold by gestures (`configs/phase4_scaffolding_villain.yaml`).
`release` may be a list, each released at its own time. A release acts on glue only and goes as if it broke: a joint
with a successor hands over to it, one without is gone. So parts cut under `bend.fracture` (glue with no successor
inside them, its own `strength` factor and `bullet_glue_strength`) break apart when released, and `weak_joints`
(`{name prefix: {strength: RODEO factor, bullet: Bullet impulse}}`) weakens the joints between a part and the rest
(the smaller where both are weak). In Bullet, glue breaks only by hits, so a weak joint tears where it hits; the
crumpled villain shot snaps its planks in the clench with timed releases (`configs/phase4_scaffolding_villain_crumple.yaml`). Houdini's Soft attributes `enableangular`, `enableplasticity` and
`enableangularplasticity` must be integers, as RBD Constraint Properties writes them: Bullet ignores float ones.

What differs from Houdini's Bullet solver, so far:
- Fractured pieces touch; contact here needs a gap. Every piece is shrunk by `inset` (2.5 mm) for the
  simulation only. Houdini shows the original pieces, so two pieces pressed together can be seen to overlap by up to about
  twice `inset`, although the solved shapes do not touch. Pieces that start with a gap of their own need no inset (0).
- Jagged or curved pieces can fold when they are shrunk ("a piece that is not convex folds"). Give the solver convex parts instead:
  Convex Decomposition (by `name`, the default setup; Max Concavity 0.05 suited a 1.2 m concrete tube) before the pack. The parts of one
  piece share its name, move as one body and never collide with each other; each part is shrunk on its own. The rollout can then move
  the original pieces, which carry the same names.
- Pieces that never move (`active` 0) are not subdivided by `max_edge`.
- Glue is a stiff spring with a strength in force per area (`glue.stiffness_per_area`, `glue.strength_per_area`),
  not Bullet's impulse threshold. A constraint's area is its `area` attribute, else the smaller piece's
  volume^(2/3) shared among the constraints between those two pieces. With Break as Houdini Glue (`houdini_glue: true`)
  a bond breaks as Houdini's glue does instead: by the impulse of hits, at its own `strength` [N·s], `impulse_halflife`
  and `propagate_rate`, shared out between neighbours by the rule in Houdini's Glue Constraint Relationship help.
- Soft constraints (`constraint_name` Soft) are read with the attributes RBD Constraint Properties writes: `stiffness`
  and `angularstiffness` are frequencies [Hz], with `dampingratio`, `constraint_type`, and plasticity (`plasticthreshold`,
  `plasticthresholdratio`, `plasticrate`, `plastichardening`, the angular ones in degrees). A glue bond with
  `next_constraint_name` Soft turns into that Soft constraint where it breaks, at the pose it broke in: bent metal
  (`configs/phase4_bending.yaml`). The Soft rest length must be 0. Other constraint types are listed as not solved.
- Glue that has turned soft, and a glued pair whose bond is breakable only by impulse, are checked for contact.
- The ground is a plane at `ground` (y = 0), not a piece.

`verify_bridge.py` builds a fractured, glued wall and a thrown ball in Houdini, runs the whole loop and checks
the pieces Houdini shows against the rollout:

    hython tools/houdini/verify_bridge.py results/<date>_phase4_bridge/wall --render

## Comparing with Bullet

`solve_bullet.py` runs a scene file of the bridge through Houdini's RBD Bullet Solver: same pieces, masses, velocities,
glue network, friction and gravity, one run per setup and glue strength, written as rollouts that the same metrics read.
A setup can also give the pieces point attributes (`bullet_georep: concave`) or other collision shapes (a ring cut into
convex segments). Two experiments use it, from WSL, with `--hython` pointing at Houdini's `hython.exe`:

    tools/wsl/py.sh experiments/phase4_bullet_ab.py --hython <hython.exe>       # the glued wall
    tools/wsl/py.sh experiments/phase4_hard_contacts.py --hython <hython.exe>   # tall stack, loaded rubble, chain

Glue strengths do not convert: Bullet's is an impulse per bond, RODEO's a force per area. Leave the glue constraint's
*Default Operation* at its default; at *Set Never* the solver ignores the strength attribute and nothing breaks.

## Loading a rollout

`rodeo.io.export.save_rollout` writes one `.npz` per simulation (per-frame `p`, `A` per piece, rest
geometry, piece names, fps). Two Python SOP scripts read it:

1. **`rodeo_build_rest.py`**: Python SOP with no input. Creates the rest geometry with a primitive
   `name` attribute (`piece0`, `piece1`, …). Follow with a **Pack** SOP (Pack by Name on, Name Attribute =
   `name`, Transfer Attributes = `name`) or an **Assemble** SOP (Create Packed Geometry on).
2. **`rodeo_apply.py`**: Python SOP after the packed geometry. Sets each packed primitive's `transform`
   intrinsic and point `P` for the current frame, matched by `name`.

Both need a String spare parameter `npz` on the Python SOP with the file path. Set the scene FPS to the
file's `fps` (60 for the Phase 1 exports). To drive your own fractured geometry instead of step 1, the
piece names and rest positions must match the ones the simulation was built from.

Convention: the file stores `x = p + A (x_rest − com_rest)` (column vectors). Houdini packed primitives
use row vectors, `x = P + (x_rest − pivot) · M`, so `M = Aᵀ` and `P = p + A (pivot − com_rest)`.
`tests/test_export.py` checks this algebra.

### Checked inside Houdini

`verify_rollout.py` builds exactly that network with the two scripts above, compares the unpacked points
with the file at five frames, checks that the polygons face outward, saves a `.hip` and (with `--render`)
a viewport video:

    hython tools/houdini/verify_rollout.py results/<run>/<scene>/newton.npz <out_dir> --render

`tools/dcc/houdini_all.ps1` runs it over the benchmark scenes. Result (Houdini 21.0.671, 2026-12-11): all
35 Phase 1 reference rollouts match the file to under 1 µm; see the `EXPERIMENTS.md` entry of that date.
The first run in Houdini found that `rodeo_apply.py` called `PackedPrim.setTransform` with a 3×3 matrix,
which Houdini rejects; it now writes the `transform` intrinsic directly.

The video is a viewport (OpenGL ROP) render: no ground shadows. Open the saved `.hip` to look around, or
to render with Karma.
