# Rollouts in DCCs: Houdini, Blender, Godot

A rollout is one `.npz` written by `rodeo.io.export.save_rollout`. Three ways in, each with a check that
compares what the application shows with the file:

| Application | Loader | Batch script | What comes out |
|---|---|---|---|
| Houdini 21 | `tools/houdini/` (Python SOPs on packed primitives, exact affine `A`) | `houdini_all.ps1` | `.hip`, viewport `.mp4`, `*_houdini_check.json` |
| Blender 5.2 | `tools/blender/rodeo_import.py` (one object per piece, keyed every frame) | `blender_all.ps1` | `.blend`, EEVEE `.mp4`, animated `.glb`, `*_blender_check.json` |
| Godot 4.2 | `tools/godot/` (viewer project, loads the `.glb` at run time) | `godot_all.ps1` | movie `.mp4`, `*_godot_check.json` |

    pwsh tools/dcc/houdini_all.ps1 -Solvers newton,block,nedo_points,nedo_raw,nedo_balanced
    pwsh tools/dcc/blender_all.ps1 -Set reference        # then -Set avbd
    pwsh tools/dcc/godot_all.ps1 -Set reference -Movies "*_newton"
    pwsh tools/dcc/compare.ps1                           # side-by-side videos per scene
    pwsh tools/dcc/summarize.ps1                         # metrics.json + summary.md from the check files
    pwsh tools/dcc/visual_record.ps1                     # contact sheet + grid video of the Godot movies (tracked)

Outputs go to `results/2026-12-11_phase1_dcc/<application>/`. Videos, scenes and glTFs are not tracked
by git (see `.gitignore`); `metrics.json` and `summary.md` are.

## Things to know

- **Axes.** The file is y-up, like Houdini, glTF and Godot. Blender is z-up; the importer maps
  `(x, y, z) → (x, −z, y)`.
- **The glTF is written by `rodeo/io/gltf.py`**, not by Blender's exporter (the Blender script only adds
  its camera and ground). Blender's exporter drops a rotation channel whose quaternion components all stay
  within 1e-4: 11 of the 39 bricks of the resting wall lost theirs, about 0.01° each. `tests/test_gltf.py`
  covers the writer.
- **Rotation only outside Houdini.** Object keyframes and glTF hold translation and rotation, so the
  Blender and Godot paths replace the affine matrix `A` by its nearest rotation. The check reports how far
  that moves a vertex (`stretch_dropped_m`). Houdini gets `A` itself.
- **Frames.** Stored frame `f` is Houdini/Blender frame `f + 1` and glTF time `f / fps`.
- **One glTF animation**, named `Scene`, drives all pieces. For Unreal, import the same `.glb` (not tried
  here).
- **Godot import settings that matter** (the viewer sets them; an editor import needs them set by hand):
  animation FPS = the file's (default 30 resamples it), trimming off, "remove immutable tracks" off.
- **Godot's AnimationPlayer is slightly off for pieces lying on their side.** With every key correct in
  the track, Godot 4.2.2 still showed rotations up to 0.2° off (matrix entries off by up to 3.8e-3) on the
  collapsing AVBD stacks and wall, for pieces within a fraction of a degree of a 90° pitch. The viewer
  therefore samples the tracks itself and writes quaternions to the nodes, which matches the file to
  float32 accuracy; `--player` shows the stock behaviour.
- **Camera.** Blender frames every rollout of a scene on that scene's projected-Newton reference, so the
  videos of different solvers line up. The glTF carries that camera; the Godot viewer uses it.
- **Godot viewer.** Plays in real time at the file's frame rate whatever the display rate; recordings
  (`--quit` or `--write-movie`) show one stored frame per rendered frame. Space pauses, Left/Right step a
  frame, R restarts, Esc quits.
  `godot --path tools/godot -- --glb <file.glb>`
