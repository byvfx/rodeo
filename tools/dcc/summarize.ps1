# Collect the per-rollout check files of the DCC pass into metrics.json and summary.md (both tracked by git).
param([string]$Root = "results/2026-12-11_phase1_dcc")
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$base = "$repo/$Root"

$found = 0   # report files present, readable or not
function Read-Checks([string]$Dir, [string]$Suffix) {
    $rows = @{}
    foreach ($file in Get-ChildItem "$Dir/*$Suffix" -ErrorAction SilentlyContinue) {
        # An empty, truncated or half-written report is a failed check, not a missing one: it must show up
        # as failed instead of as a row of blanks that counts for nothing.
        $report = $null
        try { $report = Get-Content $file.FullName -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop } catch { }
        $script:found++
        if (-not ($report -is [pscustomobject] -and $report.passed -is [bool])) {
            $report = [pscustomobject]@{ passed = $false; error = "empty or unreadable report: $($file.Name)" }
        }
        $rows[$file.Name.Substring(0, $file.Name.Length - $Suffix.Length)] = $report
    }
    return $rows
}
function Format-Micron($value) { if ($null -eq $value) { "–" } else { "{0:n3}" -f ($value * 1e6) } }

$houdini = Read-Checks "$base/houdini" "_houdini_check.json"
$sets = [ordered]@{}
foreach ($set in "reference", "avbd") {
    $sets[$set] = @{
        blender = Read-Checks "$base/blender/$set" "_blender_check.json"
        godot = Read-Checks "$base/godot/$set" "_godot_check.json"
    }
}
$gpu = (Get-CimInstance Win32_VideoController | Where-Object Name -match "NVIDIA" | Select-Object -First 1).Name
$count = { param($pattern) @(Get-ChildItem $pattern -ErrorAction SilentlyContinue).Count }

$rollouts = @()
$lines = @("# Phase 1 rollouts in Houdini, Blender and Godot", "",
           "Largest difference between what each application shows and the simulation file, in micrometres,",
           "over five frames per rollout (Godot: up to ten). `stretch dropped` is how far a vertex moves when the affine",
           "matrix is replaced by its nearest rotation (Blender and Godot only hold rotations). Godot rotation is the", "largest difference in a rotation-matrix entry. – means not run.", "")
foreach ($set in $sets.Keys) {
    $blender = $sets[$set].blender; $godot = $sets[$set].godot
    # A row for every rollout any application reported on, so a check that failed in one of them is listed
    # even when another never ran. Houdini was only run on the reference rollouts and names them the same way.
    $names = @($blender.Keys) + @($godot.Keys)
    if ($set -eq "reference") { $names += @($houdini.Keys) }
    $names = @($names | Sort-Object -Unique)
    if ($names.Count -eq 0) { continue }
    $lines += @("## $set", "", "| rollout | pieces | tris | frames | Houdini µm | Blender µm | stretch dropped µm | Godot µm | Godot rotation |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    foreach ($name in $names) {
        $b = $blender[$name]; $g = $godot[$name]
        $h = if ($set -eq "reference") { $houdini[$name] } else { $null }
        # Blender's and Houdini's reports carry the rollout's size; Godot's, and the placeholder a batch
        # writes when an application produced no report, do not.
        $shape = @($b, $h) | Where-Object { $_ -and $null -ne $_.pieces } | Select-Object -First 1
        $rollouts += [ordered]@{
            set = $set; rollout = $name; pieces = $shape.pieces; triangles = $shape.triangles
            stored_frames = $shape.stored_frames; fps = $shape.fps
            houdini_max_error_m = $h.max_error_m; houdini_outward_normals = $h.outward_normal_fraction; houdini_passed = $h.passed
            blender_max_error_m = $b.max_error_m; stretch_dropped_m = $b.stretch_dropped_m; blender_passed = $b.passed
            godot_max_position_error_m = $g.max_position_error_m; godot_max_rotation_error = $g.max_rotation_error; godot_passed = $g.passed
        }
        $rotation = if ($g -and $null -ne $g.max_rotation_error) { "{0:e1}" -f $g.max_rotation_error } else { "–" }
        $size = @($shape.pieces, $shape.triangles, $shape.stored_frames) | ForEach-Object { if ($null -eq $_) { "–" } else { $_ } }
        $lines += "| $name | $($size -join ' | ') | $(Format-Micron $h.max_error_m) | $(Format-Micron $b.max_error_m) | $(Format-Micron $b.stretch_dropped_m) | $(Format-Micron $g.max_position_error_m) | $rotation |"
    }
    $lines += ""
}
# No report file at all (a wrong -Root, or nothing has run): leave the tracked metrics.json and summary.md
# as they are. Reports that exist but cannot be read are results, and are written below as failures.
if ($found -eq 0) { "FAILED: no check report under $Root; metrics.json and summary.md were not touched"; exit 1 }
$failed = @($rollouts | Where-Object { $_.houdini_passed -eq $false -or $_.blender_passed -eq $false -or $_.godot_passed -eq $false })
# The table has no pass column: name the failures, so a row of dashes from an unreadable report is not read as "not run".
if ($failed.Count) { $lines += @("## Failed", "", (($failed | ForEach-Object { "$($_.set)/$($_.rollout)" }) -join ", "), "") }
$metrics = [ordered]@{
    date = "2026-12-11"
    gpu = $gpu
    houdini = ($houdini.Values | Select-Object -First 1).houdini
    blender = ($sets.reference.blender.Values | Select-Object -First 1).blender
    godot = ($sets.reference.godot.Values | Select-Object -First 1).godot
    checked = [ordered]@{
        houdini = @($rollouts | Where-Object { $null -ne $_.houdini_passed }).Count
        blender = @($rollouts | Where-Object { $null -ne $_.blender_passed }).Count
        godot = @($rollouts | Where-Object { $null -ne $_.godot_passed }).Count
    }
    failed = @($failed | ForEach-Object { $_.rollout })
    videos = [ordered]@{
        houdini = & $count "$base/houdini/*.mp4"
        blender = (& $count "$base/blender/reference/*.mp4") + (& $count "$base/blender/avbd/*.mp4")
        godot = (& $count "$base/godot/reference/*.mp4") + (& $count "$base/godot/avbd/*.mp4")
        compare = & $count "$base/compare/*.mp4"
    }
    rollouts = $rollouts
}
$metrics | ConvertTo-Json -Depth 6 | Set-Content "$base/metrics.json" -Encoding utf8
$lines | Set-Content "$base/summary.md" -Encoding utf8
"houdini $($metrics.checked.houdini), blender $($metrics.checked.blender), godot $($metrics.checked.godot) checked; failed: $($failed.Count)"
"videos: " + (($metrics.videos.GetEnumerator() | ForEach-Object { "$($_.Key) $($_.Value)" }) -join ", ")
# The files above are written even when a check failed; the exit code says whether they describe a clean pass.
if ($failed.Count) { "FAILED: " + (($failed | ForEach-Object { $_.rollout }) -join ", "); exit 1 }
