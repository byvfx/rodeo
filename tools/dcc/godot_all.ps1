# Import the animated glTFs into Godot: check every one headless, and record a movie of those that match.
#   pwsh tools/dcc/godot_all.ps1 -Set reference [-Movies "*_newton"]
# The glTFs come from tools/dcc/blender_all.ps1. Movies need a real window; it is opened off-screen
# (position 6000,6000) and does not take focus.
param(
    [ValidateSet("reference", "avbd")][string]$Set = "reference",
    [string]$Source = "results/2026-12-11_phase1_dcc/blender",
    [string]$Out = "results/2026-12-11_phase1_dcc/godot",
    [string]$Movies = "",
    [switch]$Force
)
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$godot = (Get-Command godot_console -ErrorAction SilentlyContinue).Source
if (-not $godot) { throw "godot_console not found on PATH" }
$dir = "$repo/$Out/$Set"
New-Item -ItemType Directory -Force $dir | Out-Null
$failed = @()
foreach ($glb in Get-ChildItem "$repo/$Source/$Set/*.glb") {
    $lines = & $godot --headless --path "$repo/tools/godot" -- --glb $glb.FullName --check --no-play 2>&1
    $matches_file = $LASTEXITCODE -eq 0
    if (-not $matches_file) { $failed += "$($glb.BaseName) (check)" }
    $line = $lines |
        Select-String "godot check" | Select-Object -First 1
    "$line"
    Move-Item -Force ($glb.FullName -replace '\.glb$', '.godot_check.json') "$dir/$($glb.BaseName)_godot_check.json" -ErrorAction SilentlyContinue
    $mp4 = "$dir/$($glb.BaseName).mp4"
    if ($matches_file -and $Movies -and $glb.BaseName -like $Movies -and ($Force -or -not (Test-Path $mp4))) {
        $avi = "$dir/$($glb.BaseName).avi"
        Remove-Item $avi -ErrorAction SilentlyContinue
        & $godot --path "$repo/tools/godot" --write-movie $avi --fixed-fps 60 --resolution 1280x720 --position 6000,6000 -- --glb $glb.FullName --quit 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $avi)) {
            $failed += "$($glb.BaseName) (recording)"
            continue
        }
        # Encode next to the target and move it into place only when ffmpeg succeeded, so a failed encode
        # leaves neither a partial mp4 (which a later run would take for done) nor a deleted recording.
        $partial = "$dir/$($glb.BaseName).partial.mp4"
        ffmpeg -y -loglevel error -i $avi -an -pix_fmt yuv420p -crf 18 $partial
        if ($LASTEXITCODE -ne 0) {
            $failed += "$($glb.BaseName) (encoding; recording kept: $avi)"
            Remove-Item $partial -ErrorAction SilentlyContinue
            continue
        }
        Move-Item -Force $partial $mp4
        Remove-Item $avi -ErrorAction SilentlyContinue
    }
}
if ($failed) { "FAILED: $($failed -join ', ')"; exit 1 } else { "all passed" }
