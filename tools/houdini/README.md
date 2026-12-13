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
