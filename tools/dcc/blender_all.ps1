# Import rollouts into Blender, check them, render a video and write an animated glTF for each.
#   pwsh tools/dcc/blender_all.ps1 -Set reference      # results/2026-12-11_phase1_reference/<scene>/<solver>.npz
#   pwsh tools/dcc/blender_all.ps1 -Set avbd           # results/2026-12-11_phase1_avbd_tune/final/*.npz
# Every video of a scene is framed on that scene's projected-Newton reference, so they line up side by side.
param(
    [ValidateSet("reference", "avbd")][string]$Set = "reference",
    [string]$Out = "results/2026-12-11_phase1_dcc/blender",
    [string]$Match = "*",
    [switch]$NoRender,
    [switch]$Force
)
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$blender = Get-ChildItem "C:/Program Files/Blender Foundation/Blender */blender.exe" |
    Sort-Object { [version]($_.Directory.Name -replace '[^0-9.]') } | Select-Object -Last 1
if (-not $blender) { throw "blender.exe not found" }
if (-not $NoRender -and -not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { "FAILED: ffmpeg not found on PATH; it writes the videos (or pass -NoRender)"; exit 1 }
$reference = "$repo/results/2026-12-11_phase1_reference"
$labels = @{
    newton = "projected Newton (reference)"; block = "block descent (VBD-style, 50 it cap)"
    nedo_points = "NeDO zero-shot, frame points, 30 it"; nedo_raw = "NeDO zero-shot, raw q rows, 30 it"
    nedo_balanced = "NeDO zero-shot, balanced points, 30 it"
    avbd_tuned = "Newton AVBD, tuned"; nedo_world_gap5 = "NeDO authors rigid checkpoint"
}
$scenes = (Get-ChildItem $reference -Directory).Name | Sort-Object Length -Descending

$jobs = @()
if ($Set -eq "reference") {
    foreach ($scene in $scenes) {
        foreach ($npz in Get-ChildItem "$reference/$scene/*.npz") {
            $jobs += [pscustomobject]@{ Npz = $npz.FullName; Name = "${scene}_$($npz.BaseName)"; Scene = $scene
                Title = "$scene - $($labels[$npz.BaseName])" }
        }
    }
} else {
    foreach ($npz in Get-ChildItem "$repo/results/2026-12-11_phase1_avbd_tune/final/*.npz") {
        $scene = $scenes | Where-Object { $npz.BaseName.StartsWith("${_}_") } | Select-Object -First 1
        $prefix = if ($scene) { $scene } else { ($npz.BaseName -split "_(avbd|nedo)")[0] }
        $rest = $npz.BaseName.Substring($prefix.Length + 1)
        if ($rest -notmatch '^(?<solver>.+)_fps(?<fps>\d+)_it(?<it>\d+)$') { continue }
        $jobs += [pscustomobject]@{ Npz = $npz.FullName; Name = $npz.BaseName; Scene = $scene
            Title = "$prefix - $($labels[$Matches.solver]), dt 1/$($Matches.fps), $($Matches.it) it" }
    }
}
$jobs = @($jobs | Where-Object { $_.Name -like $Match })
if ($jobs.Count -eq 0) { "FAILED: no rollouts of set '$Set' match '$Match'; nothing was checked"; exit 1 }
$dir = "$repo/$Out/$Set"
$failed = @()
$i = 0
$cachedCount = 0
foreach ($job in $jobs) {
    $i++
    # Skip only what is already done *and passed*: a failed check also leaves its report (and video) behind,
    # and a run of the importer by hand may have left a report without the files the next steps read.
    $stem = "$dir/$($job.Name)"
    $report = "${stem}_blender_check.json"
    $needed = @($report, "$stem.glb", "$stem.expected.json")       # the last two are what godot_all.ps1 reads
    if (-not $NoRender) { $needed += "$stem.mp4" }
    if ($job.Name -like "*_newton") { $needed += "$stem.blend" }
    $cached = $false
    if (-not $Force -and -not ($needed | Where-Object { -not (Test-Path $_) })) {
        try { $cached = (Get-Content $report -Raw | ConvertFrom-Json).passed -eq $true } catch { $cached = $false }
    }
    if ($cached) { $cachedCount++; continue }
    # From here the earlier report is out of date. Remove it, so that a run that dies before writing a new one
    # (during the render, say) cannot leave the old pass standing for the cache and for summarize.ps1.
    Remove-Item $report -ErrorAction SilentlyContinue
    # --python-exit-code: without it an uncaught exception in the script still exits Blender with 0.
    $argv = @("-b", "--python-exit-code", "1", "-P", "$repo/tools/blender/rodeo_import.py", "--", $job.Npz, $dir,
              "--name", $job.Name, "--title", $job.Title, "--glb")
    if ($job.Scene -and (Test-Path "$reference/$($job.Scene)/newton.npz")) {
        $argv += @("--fit", "$reference/$($job.Scene)/newton.npz")
    }
    if (-not $NoRender) { $argv += "--render" }
    if ($job.Name -like "*_newton") { $argv += "--blend" }
    $start = Get-Date
    $lines = & $blender.FullName @argv 2>&1
    $code = $LASTEXITCODE
    $summary = ($lines | Select-String '^  "(max_error_m|stretch_dropped_m)"' | ForEach-Object { $_.Line.Trim() }) -join " "
    "[{0}/{1}] {2} exit={3} {4:n0}s {5}" -f $i, $jobs.Count, $job.Name, $code, ((Get-Date) - $start).TotalSeconds, $summary
    if (-not (Test-Path $report)) {
        [ordered]@{ passed = $false; error = "the importer wrote no report (exit code $code)"
                    output = @($lines | Select-Object -Last 8 | ForEach-Object { "$_" }) } |
            ConvertTo-Json | Set-Content $report -Encoding utf8
    }
    $passed = $false
    try { $passed = (Get-Content $report -Raw | ConvertFrom-Json).passed -eq $true } catch { }
    # A pass also needs everything the run was asked for (the video above all) to be on disk.
    $missing = @($needed | Where-Object { -not (Test-Path $_) } | Split-Path -Leaf)
    if ($missing) { "  missing: $($missing -join ', ')" }
    if ($code -ne 0 -or -not $passed -or $missing) { $failed += $job.Name; $lines | Select-Object -Last 8 }
}
if ($failed) { "FAILED: $($failed -join ', ')"; exit 1 }
"all passed: $($jobs.Count - $cachedCount) checked now, $cachedCount already done"
