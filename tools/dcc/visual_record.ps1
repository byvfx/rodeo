# A visual record small enough to keep in git, made from the Godot movies of the reference rollouts
# (tools/dcc/godot_all.ps1 -Set reference -Movies "*_newton"):
#   <Root>/visual_record/godot_reference.png   one row per scene, four frames each (first, 1/3, 2/3, last)
#   <Root>/visual_record/godot_reference.mp4   all scenes playing side by side
# Godot is the application used because its check is the strictest of the three (positions equal at float32)
# and a recording takes seconds. The full-size videos and the .hip/.blend scenes stay untracked.
param(
    [string]$Root = "results/2026-12-11_phase1_dcc",
    [string]$Solver = "newton"
)
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { "FAILED: ffmpeg not found on PATH"; exit 1 }
$source = "$repo/$Root/godot/reference"
$out = "$repo/$Root/visual_record"
$videos = @(Get-ChildItem "$source/*_$Solver.mp4" -ErrorAction SilentlyContinue | Sort-Object Name)
if ($videos.Count -eq 0) { "FAILED: no *_$Solver.mp4 in $Root/godot/reference (run godot_all.ps1 with -Movies first)"; exit 1 }
New-Item -ItemType Directory -Force $out | Out-Null
$work = Join-Path ([System.IO.Path]::GetTempPath()) "rodeo_visual_record_$PID"
New-Item -ItemType Directory -Force $work | Out-Null
$font = "fontfile='C\:/Windows/Fonts/segoeui.ttf'"
$width, $height = 480, 270

try {
    # Contact sheet: one strip of four frames per scene, strips stacked.
    $strips = @()
    foreach ($video in $videos) {
        $scene = $video.BaseName.Substring(0, $video.BaseName.Length - $Solver.Length - 1)
        $last = [int](ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $video.FullName) - 1
        if ($LASTEXITCODE -ne 0 -or $last -lt 0) { throw "cannot read $($video.Name)" }
        $picks = @(0, [int][math]::Round($last / 3), [int][math]::Round(2 * $last / 3), $last)
        $select = ($picks | ForEach-Object { "eq(n\,$_)" }) -join "+"
        $label = "drawtext=${font}:text='$scene   frames $($picks -join ', ') of $last':x=12:y=h-30:fontsize=18:fontcolor=black@0.85"
        $strip = "$work/$scene.png"
        ffmpeg -y -loglevel error -i $video.FullName -vf "select='$select',scale=${width}:${height},tile=4x1,$label" -frames:v 1 $strip
        if ($LASTEXITCODE -ne 0) { throw "ffmpeg failed on $($video.Name)" }
        $strips += $strip
    }
    $inputs = $strips | ForEach-Object { @("-i", $_) }
    $sheet = "$work/sheet.png"
    ffmpeg -y -loglevel error @inputs -filter_complex "vstack=inputs=$($strips.Count)" -frames:v 1 $sheet
    if ($LASTEXITCODE -ne 0) { throw "ffmpeg failed stacking the contact sheet" }

    # Grid video: every scene side by side, four to a row.
    $columns = 4
    $inputs = @(); $filters = @(); $layout = @()
    for ($i = 0; $i -lt $videos.Count; $i++) {
        $scene = $videos[$i].BaseName.Substring(0, $videos[$i].BaseName.Length - $Solver.Length - 1)
        $inputs += @("-i", $videos[$i].FullName)
        $filters += "[${i}:v]scale=${width}:${height},drawtext=${font}:text='$scene':x=12:y=h-30:fontsize=18:fontcolor=black@0.85[v$i]"
        $layout += "$($width * ($i % $columns))_$($height * [math]::Floor($i / $columns))"
    }
    $tags = (0..($videos.Count - 1) | ForEach-Object { "[v$_]" }) -join ""
    $graph = ($filters -join ";") + ";${tags}xstack=inputs=$($videos.Count):layout=$($layout -join '|'):fill=white:shortest=1"
    $grid = "$work/grid.mp4"
    ffmpeg -y -loglevel error @inputs -filter_complex $graph -pix_fmt yuv420p -crf 26 $grid
    if ($LASTEXITCODE -ne 0) { throw "ffmpeg failed on the grid video" }

    # Both made: only now replace what is there.
    Move-Item -Force $sheet "$out/godot_reference.png"
    Move-Item -Force $grid "$out/godot_reference.mp4"
    "wrote $Root/visual_record/godot_reference.png and .mp4 from $($videos.Count) Godot movies"
} catch {
    "FAILED: $_"
    exit 1
} finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
