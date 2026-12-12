# Check the Houdini loader on every rollout given (default: the Newton reference of each benchmark scene)
# and render a viewport video of each.   pwsh tools/dcc/houdini_all.ps1 [-Solvers newton,block] [-NoRender]
param(
    [string[]]$Solvers = @("newton"),
    [string]$Source = "results/2026-12-11_phase1_reference",
    [string]$Out = "results/2026-12-11_phase1_dcc/houdini",
    [switch]$NoRender
)
$repo = (Resolve-Path "$PSScriptRoot/../..").Path
$Solvers = $Solvers | ForEach-Object { $_ -split "," }   # `pwsh -File` passes a,b,c as one string
$hython = Get-ChildItem "C:/Program Files/Side Effects Software/Houdini */bin/hython.exe" |
    Sort-Object FullName | Select-Object -Last 1
if (-not $hython) { throw "hython.exe not found" }
if (-not $NoRender -and -not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) { "FAILED: ffmpeg not found on PATH; it writes the videos (or pass -NoRender)"; exit 1 }
$failed = @()
$checked = 0
foreach ($scene in Get-ChildItem "$repo/$Source" -Directory) {
    foreach ($solver in $Solvers) {
        $npz = Join-Path $scene.FullName "$solver.npz"
        if (-not (Test-Path $npz)) { continue }
        $checked++
        # Remove the earlier report first: if hython dies before writing a new one (during the render, say),
        # the old pass must not stand for summarize.ps1.
        $report = "$repo/$Out/$($scene.Name)_${solver}_houdini_check.json"
        Remove-Item $report -ErrorAction SilentlyContinue
        $args_ = @("$repo/tools/houdini/verify_rollout.py", $npz, "$repo/$Out", "--name", "$($scene.Name)_$solver")
        if (-not $NoRender) { $args_ += "--render" }
        $lines = & $hython.FullName @args_ 2>&1
        $code = $LASTEXITCODE
        $lines | Select-String '^  "max_error_m"|"passed"' | ForEach-Object { "$($scene.Name)/$solver $($_.Line.Trim())" }
        if (-not (Test-Path $report)) {
            New-Item -ItemType Directory -Force "$repo/$Out" | Out-Null
            [ordered]@{ passed = $false; error = "hython wrote no report (exit code $code)"
                        output = @($lines | Select-Object -Last 8 | ForEach-Object { "$_" }) } |
                ConvertTo-Json | Set-Content $report -Encoding utf8
        }
        $passed = $false
        try { $passed = (Get-Content $report -Raw | ConvertFrom-Json).passed -eq $true } catch { }
        # A pass also needs the video the run was asked for to be on disk.
        $noVideo = -not $NoRender -and -not (Test-Path "$repo/$Out/$($scene.Name)_$solver.mp4")
        if ($noVideo) { "  missing: $($scene.Name)_$solver.mp4" }
        if ($code -ne 0 -or -not $passed -or $noVideo) { $failed += "$($scene.Name)/$solver"; $lines | Select-Object -Last 8 }
    }
}
if ($checked -eq 0) { "FAILED: no rollouts found for solvers '$($Solvers -join ',')' under $Source; nothing was checked"; exit 1 }
if ($failed) { "FAILED: $($failed -join ', ')"; exit 1 } else { "all passed: $checked checked" }
