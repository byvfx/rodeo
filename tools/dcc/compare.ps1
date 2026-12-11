# Side-by-side videos from the Blender renders (all framed on the same camera per scene).
#   <scene>_solvers.mp4    projected Newton | block descent | NeDO zero-shot (raw q rows)
#   <scene>_baselines.mp4  projected Newton | Newton AVBD tuned, dt 1/300, 10 it | NeDO authors' checkpoint, dt 1/120, 30 it
#   all_scenes_newton.mp4  the seven reference scenes in one grid
param([string]$Root = "results/2026-12-11_phase1_dcc")
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$ref = "$repo/$Root/blender/reference"
$avbd = "$repo/$Root/blender/avbd"
$out = "$repo/$Root/compare"
New-Item -ItemType Directory -Force $out | Out-Null

function Join-Videos([string[]]$Videos, [string]$Target, [int]$Columns) {
    $missing = $Videos | Where-Object { -not (Test-Path $_) }
    if ($missing) { "skip $(Split-Path $Target -Leaf): missing $(($missing | Split-Path -Leaf) -join ', ')"; return }
    $inputs = @(); $filters = @(); $layout = @()
    for ($i = 0; $i -lt $Videos.Count; $i++) {
        $inputs += @("-i", $Videos[$i])
        $filters += "[${i}:v]scale=640:360[v$i]"
        $layout += "$(640 * ($i % $Columns))_$(360 * [math]::Floor($i / $Columns))"
    }
    $tags = (0..($Videos.Count - 1) | ForEach-Object { "[v$_]" }) -join ""
    $graph = ($filters -join ";") + ";${tags}xstack=inputs=$($Videos.Count):layout=$($layout -join '|'):fill=white:shortest=1"
    ffmpeg -y -loglevel error @inputs -filter_complex $graph -pix_fmt yuv420p -crf 18 $Target
    "wrote $(Split-Path $Target -Leaf)"
}

$scenes = (Get-ChildItem "$repo/results/2026-12-11_phase1_reference" -Directory).Name
foreach ($scene in $scenes) {
    Join-Videos @("$ref/${scene}_newton.mp4", "$ref/${scene}_block.mp4", "$ref/${scene}_nedo_raw.mp4") "$out/${scene}_solvers.mp4" 3
    Join-Videos @("$ref/${scene}_newton.mp4", "$avbd/${scene}_avbd_tuned_fps300_it10.mp4",
                  "$avbd/${scene}_nedo_world_gap5_fps120_it30.mp4") "$out/${scene}_baselines.mp4" 3
}
Join-Videos @($scenes | ForEach-Object { "$ref/${_}_newton.mp4" }) "$out/all_scenes_newton.mp4" 4
