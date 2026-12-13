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
if ($Movies -and -not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { "FAILED: ffmpeg not found on PATH; it encodes the movies (or leave out -Movies)"; exit 1 }
$dir = "$repo/$Out/$Set"
New-Item -ItemType Directory -Force $dir | Out-Null
$failed = @()
$glbs = @(Get-ChildItem "$repo/$Source/$Set/*.glb" -ErrorAction SilentlyContinue)
if ($glbs.Count -eq 0) { "FAILED: no .glb in $Source/$Set (run blender_all.ps1 first); nothing was checked"; exit 1 }
foreach ($glb in $glbs) {
    # The viewer writes its report next to the glb. Remove any earlier result first: if the viewer dies
    # before writing (a glb that no longer loads), an old passing report must not stand in for this run.
    $written = $glb.FullName -replace '\.glb$', '.godot_check.json'
    $report = "$dir/$($glb.BaseName)_godot_check.json"
    Remove-Item $written, $report -ErrorAction SilentlyContinue
    $lines = & $godot --headless --path "$repo/tools/godot" -- --glb $glb.FullName --check --no-play 2>&1
    $code = $LASTEXITCODE
    if (Test-Path $written) {
        Move-Item -Force $written $report
        "$($lines | Select-String 'godot check' | Select-Object -First 1)"
    } else {
        [ordered]@{ passed = $false; error = "the viewer wrote no report (exit code $code)"
                    output = @($lines | Select-Object -Last 5 | ForEach-Object { "$_" }) } |
            ConvertTo-Json | Set-Content $report -Encoding utf8
        "godot check $($glb.Name): no report, exit code $code"
    }
    $matches_file = $code -eq 0 -and (Get-Content $report -Raw | ConvertFrom-Json).passed -eq $true
    if (-not $matches_file) { $failed += "$($glb.BaseName) (check)" }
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
        # The recording holds one stored frame per movie frame at the capture rate (60). The rollout's own
        # rate is in the sidecar: stamp the frames with it, so a 120 fps rollout does not play at half speed.
        $fps = 60.0
        $sidecar = $glb.FullName -replace '\.glb$', '.expected.json'
        if (Test-Path $sidecar) { $fps = [double](Get-Content $sidecar -Raw | ConvertFrom-Json).fps }
        $rate = $fps.ToString("R", [cultureinfo]::InvariantCulture)
        $partial = "$dir/$($glb.BaseName).partial.mp4"
        ffmpeg -y -loglevel error -r $rate -i $avi -an -pix_fmt yuv420p -crf 18 $partial
        if ($LASTEXITCODE -ne 0) {
            $failed += "$($glb.BaseName) (encoding; recording kept: $avi)"
            Remove-Item $partial -ErrorAction SilentlyContinue
            continue
        }
        Move-Item -Force $partial $mp4
        Remove-Item $avi -ErrorAction SilentlyContinue
    }
}
if ($failed) { "FAILED: $($failed -join ', ')"; exit 1 } else { "all passed: $($glbs.Count) checked" }
