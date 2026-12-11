# Collect the per-rollout check files of the DCC pass into metrics.json and summary.md (both tracked by git).
param([string]$Root = "results/2026-12-11_phase1_dcc")
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$base = "$repo/$Root"

function Read-Checks([string]$Dir, [string]$Suffix) {
    $rows = @{}
    foreach ($file in Get-ChildItem "$Dir/*$Suffix" -ErrorAction SilentlyContinue) {
        $rows[$file.Name.Substring(0, $file.Name.Length - $Suffix.Length)] = Get-Content $file.FullName -Raw | ConvertFrom-Json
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
    if ($blender.Count -eq 0) { continue }
    $lines += @("## $set", "", "| rollout | pieces | tris | frames | Houdini µm | Blender µm | stretch dropped µm | Godot µm | Godot rotation |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    foreach ($name in ($blender.Keys | Sort-Object)) {
        $b = $blender[$name]; $h = $houdini[$name]; $g = $godot[$name]
        $rollouts += [ordered]@{
            set = $set; rollout = $name; pieces = $b.pieces; triangles = $b.triangles; stored_frames = $b.stored_frames
            fps = $b.fps
            houdini_max_error_m = $h.max_error_m; houdini_outward_normals = $h.outward_normal_fraction; houdini_passed = $h.passed
            blender_max_error_m = $b.max_error_m; stretch_dropped_m = $b.stretch_dropped_m; blender_passed = $b.passed
            godot_max_position_error_m = $g.max_position_error_m; godot_max_rotation_error = $g.max_rotation_error; godot_passed = $g.passed
        }
        $rotation = if ($g) { "{0:e1}" -f $g.max_rotation_error } else { "–" }
        $lines += "| $name | $($b.pieces) | $($b.triangles) | $($b.stored_frames) | $(Format-Micron $h.max_error_m) | $(Format-Micron $b.max_error_m) | $(Format-Micron $b.stretch_dropped_m) | $(Format-Micron $g.max_position_error_m) | $rotation |"
    }
    $lines += ""
}
$failed = @($rollouts | Where-Object { $_.houdini_passed -eq $false -or $_.blender_passed -eq $false -or $_.godot_passed -eq $false })
$metrics = [ordered]@{
    date = "2026-12-11"
    gpu = $gpu
    houdini = ($houdini.Values | Select-Object -First 1).houdini
    blender = ($sets.reference.blender.Values | Select-Object -First 1).blender
    godot = ($sets.reference.godot.Values | Select-Object -First 1).godot
    checked = [ordered]@{
        houdini = $houdini.Count
        blender = @($rollouts).Count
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
"houdini $($houdini.Count), blender $(@($rollouts).Count), godot $($metrics.checked.godot) checked; failed: $($failed.Count)"
"videos: " + (($metrics.videos.GetEnumerator() | ForEach-Object { "$($_.Key) $($_.Value)" }) -join ", ")
