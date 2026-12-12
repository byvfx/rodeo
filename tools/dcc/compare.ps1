# Side-by-side videos from the Blender renders (all framed on the same camera per scene).
#   <scene>_solvers.mp4    projected Newton | block descent | NeDO zero-shot (raw q rows)
#   <scene>_baselines.mp4  projected Newton | Newton AVBD tuned, dt 1/300, 10 it | NeDO authors' checkpoint, dt 1/120, 30 it
#   <scene>_three_apps.mp4 the projected-Newton rollout in Houdini | Blender | Godot
#   all_scenes_newton.mp4  the seven reference scenes in one grid
param([string]$Root = "results/2026-12-11_phase1_dcc")
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { "FAILED: ffmpeg not found on PATH; it writes the videos"; exit 1 }
$ref = "$repo/$Root/blender/reference"
$avbd = "$repo/$Root/blender/avbd"
$out = "$repo/$Root/compare"
New-Item -ItemType Directory -Force $out | Out-Null

function Join-Videos([string[]]$Videos, [string]$Target, [int]$Columns, [string[]]$Labels = @()) {
    $missing = $Videos | Where-Object { -not (Test-Path $_) }
    if ($missing) { "skip $(Split-Path $Target -Leaf): missing $(($missing | Split-Path -Leaf) -join ', ')"; return }
    $inputs = @(); $filters = @(); $layout = @()
    for ($i = 0; $i -lt $Videos.Count; $i++) {
        $inputs += @("-i", $Videos[$i])
        $label = if ($Labels.Count -gt $i) { ",drawtext=fontfile='C\:/Windows/Fonts/segoeui.ttf':text='$($Labels[$i])':x=14:y=h-34:fontsize=20:fontcolor=black@0.85" } else { "" }
        $filters += "[${i}:v]scale=640:360$label[v$i]"
        $layout += "$(640 * ($i % $Columns))_$(360 * [math]::Floor($i / $Columns))"
    }
    $tags = (0..($Videos.Count - 1) | ForEach-Object { "[v$_]" }) -join ""
    $graph = ($filters -join ";") + ";${tags}xstack=inputs=$($Videos.Count):layout=$($layout -join '|'):fill=white:shortest=1"
    # Encode to a side file and move it into place on success: a failed encode must not leave a partial
    # video under the final name, or replace a good one.
    $partial = $Target -replace '\.mp4$', '.partial.mp4'
    ffmpeg -y -loglevel error @inputs -filter_complex $graph -pix_fmt yuv420p -crf 18 $partial
    if ($LASTEXITCODE -ne 0) {
        Remove-Item $partial -ErrorAction SilentlyContinue
        $script:failed += Split-Path $Target -Leaf
        "FAILED $(Split-Path $Target -Leaf) (ffmpeg exit $LASTEXITCODE)"
        return
    }
    Move-Item -Force $partial $Target
    $script:written++
    "wrote $(Split-Path $Target -Leaf)"
}
$failed = @()
$written = 0

$scenes = (Get-ChildItem "$repo/results/2026-12-11_phase1_reference" -Directory).Name
foreach ($scene in $scenes) {
    Join-Videos @("$ref/${scene}_newton.mp4", "$ref/${scene}_block.mp4", "$ref/${scene}_nedo_raw.mp4") "$out/${scene}_solvers.mp4" 3
    Join-Videos @("$ref/${scene}_newton.mp4", "$avbd/${scene}_avbd_tuned_fps300_it10.mp4",
                  "$avbd/${scene}_nedo_world_gap5_fps120_it30.mp4") "$out/${scene}_baselines.mp4" 3
    Join-Videos @("$repo/$Root/houdini/${scene}_newton.mp4", "$ref/${scene}_newton.mp4", "$repo/$Root/godot/reference/${scene}_newton.mp4") `
        "$out/${scene}_three_apps.mp4" 3 @("Houdini 21 (viewport)", "Blender 5.2 (EEVEE)", "Godot 4.2")
}
Join-Videos @($scenes | ForEach-Object { "$ref/${_}_newton.mp4" }) "$out/all_scenes_newton.mp4" 4
if ($failed) { "FAILED: $($failed -join ', ')"; exit 1 }
if ($written -eq 0) { "FAILED: no comparison could be made (every input video is missing under $Root)"; exit 1 }
