# Houdini loader for RODEO rollouts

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

## Checked inside Houdini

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

## Bridge: solve a Houdini scene (Phase 4, first slice: glue)

The solver runs in the WSL environment; Houdini sends it a scene file and reads the rollout back.

1. **`rodeo_scene.py`** (Houdini's Python; needs only `hou` and numpy): `export(pieces, constraints, path, fps)`
   writes the scene file (format: `rodeo/io/scene.py`), `solve(scene, rollout, frames=…)` runs
   `tools/houdini/solve_scene.py` in WSL and returns its metrics.
2. **`rodeo_apply.py`** on the same packed pieces then plays the rollout, as above.

Inputs. Pieces: one packed primitive per piece with a `name` (Assemble with Create Packed Geometry, or Pack by
name), in their rest pose, closed surfaces; optional point attributes `active` (0: does not move), `v`, `w`,
`density`. Constraints: two-point polylines whose points carry the `name` of the piece they hold (empty: the
world), as Connect Adjacent Pieces makes them; `constraint_name` Glue (only glue is read so far), optional
primitive attributes `strength` (a multiplier; negative: unbreakable) and `area`; the `broken` group is left out.

Settings: `configs/phase4_houdini.yaml`, each one overridable from `solve(settings={"glue.strength_per_area": 1e4})`.
The solver takes whole steps of 1/120 s, so the scene's frame rate must divide 120 (24, 30, 60).

What differs from Houdini's Bullet solver, so far:
- Fractured pieces touch; contact here needs a gap. Every piece is shrunk by `inset` (2.5 mm) for the
  simulation only. Houdini shows the original pieces, so resting pieces sit `inset` apart from what they touch.
- Glue is a stiff spring with a strength in force per area (`glue.stiffness_per_area`, `glue.strength_per_area`),
  not Bullet's impulse threshold. A constraint's area is its `area` attribute, else the smaller piece's
  volume^(2/3) shared among the constraints between those two pieces.
- The ground is a plane at `ground` (y = 0), not a piece.

`verify_bridge.py` builds a fractured, glued wall and a thrown ball in Houdini, runs the whole loop and checks
the pieces Houdini shows against the rollout:

    hython tools/houdini/verify_bridge.py results/<date>_phase4_bridge/wall --render
