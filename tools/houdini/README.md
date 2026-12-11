# Houdini loader for RBD-NeDO rollouts

`rbdnedo.io.export.save_rollout` writes one `.npz` per simulation (per-frame `p`, `A` per piece, rest
geometry, piece names, fps). Two Python SOP scripts read it:

1. **`rbdnedo_build_rest.py`**: Python SOP with no input. Creates the rest geometry with a primitive
   `name` attribute (`piece0`, `piece1`, …). Follow with an **Assemble** SOP (Create Packed Geometry on)
   or **Pack** SOP (Name Attribute = `name`).
2. **`rbdnedo_apply.py`**: Python SOP after the packed geometry. Sets each packed primitive's `transform`
   intrinsic and point `P` for the current frame, matched by `name`.

Both need a String spare parameter `npz` on the Python SOP with the file path. Set the scene FPS to the
file's `fps` (60 for the Phase 1 exports). To drive your own fractured geometry instead of step 1, the
piece names and rest positions must match the ones the simulation was built from.

Convention: the file stores `x = p + A (x_rest − com_rest)` (column vectors). Houdini packed primitives
use row vectors, `x = P + (x_rest − pivot) · M`, so `M = Aᵀ` and `P = p + A (pivot − com_rest)`.
`tests/test_export.py` checks this algebra; it has not been run inside Houdini yet.
