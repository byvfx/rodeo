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
$failed = @()
foreach ($scene in Get-ChildItem "$repo/$Source" -Directory) {
    foreach ($solver in $Solvers) {
        $npz = Join-Path $scene.FullName "$solver.npz"
        if (-not (Test-Path $npz)) { continue }
        $args_ = @("$repo/tools/houdini/verify_rollout.py", $npz, "$repo/$Out")
        if (-not $NoRender) { $args_ += "--render" }
        & $hython.FullName @args_ | Select-String '^  "max_error_m"|"passed"' | ForEach-Object { "$($scene.Name)/$solver $($_.Line.Trim())" }
        if ($LASTEXITCODE -ne 0) { $failed += "$($scene.Name)/$solver" }
    }
}
if ($failed) { "FAILED: $failed"; exit 1 } else { "all passed" }
