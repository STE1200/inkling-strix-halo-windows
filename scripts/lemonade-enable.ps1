# Point Lemonade at the patched llama.cpp build and register Inkling-2-Mini with a DFlash2 (or DSpark) drafter.
#
# What this changes in Lemonade (Lemonade Server 2026.47.1, Windows):
#   1. llamacpp.vulkan_bin -> the patched build. This applies to ALL llamacpp models, not only Inkling.
#   2. registers user.Inkling-2-Mini-Draft from files on disk (main GGUF, mmproj, drafter as the "draft" checkpoint)
#   3. loads it with per-model llama-server args (only this entry gets the drafter)
#
# Lemonade Server must be running. Run this in a normal PowerShell window:
#   powershell -ExecutionPolicy Bypass -File lemonade-enable.ps1 -Bin <build-rel\bin> -Model <main.gguf> -Mmproj <mmproj.gguf> -Draft <drafter.gguf>
# Undo: lemonade-disable.ps1
param(
    [Parameter(Mandatory)] [string]$Bin,
    [Parameter(Mandatory)] [string]$Model,
    [Parameter(Mandatory)] [string]$Mmproj,
    [Parameter(Mandatory)] [string]$Draft,
    [ValidateRange(1, 7)] [int]$NMax = 3,
    [int]$CtxSize = 131072,
    [switch]$Adaptive,
    [string]$Api = "http://127.0.0.1:13305/v1",
    [string]$Lemonade = "$env:LOCALAPPDATA\lemonade_server\bin\lemonade.exe"
)
$ErrorActionPreference = 'Stop'
$name = "user.Inkling-2-Mini-Draft"

foreach ($f in @("$Bin\llama-server.exe", $Model, $Mmproj, $Draft, $Lemonade)) {
    if (-not (Test-Path -LiteralPath $f)) { Write-Host "Missing: $f" -ForegroundColor Red; exit 1 }
}
# Lemonade resolves relative paths against its own working directory, so pass absolute ones.
$Bin = (Resolve-Path -LiteralPath $Bin).Path.TrimEnd([char]92)
$Model = (Resolve-Path -LiteralPath $Model).Path
$Mmproj = (Resolve-Path -LiteralPath $Mmproj).Path
$Draft = (Resolve-Path -LiteralPath $Draft).Path

& $Lemonade unload
& $Lemonade config set "llamacpp.vulkan_bin=$Bin"

$body = @{
    model_name  = $name
    recipe      = "llamacpp"
    source      = "local_path"
    checkpoints = @{ main = $Model; mmproj = $Mmproj; draft = $Draft }
    labels      = @("chat", "reasoning", "tool-calling", "vision")
} | ConvertTo-Json -Depth 4
try {
    Invoke-RestMethod -Uri "$Api/models/register" -Method Post -ContentType "application/json" -Body $body | Out-Null
} catch {
    Write-Host "Register failed: $_" -ForegroundColor Red
    Write-Host "vulkan_bin already points to the patched build; run lemonade-disable.ps1 to undo." -ForegroundColor Yellow
    exit 1
}

# Lemonade adds --model-draft itself for the draft checkpoint. draft-dflash runs DFlash2 and DSpark drafters;
# llama.cpp picks the driver from the drafter file. probabilistic: the drafter samples like the target.
$dargs = "--spec-type draft-dflash --spec-draft-n-max $NMax --spec-draft-sampling probabilistic -ngld 99"
if ($Adaptive) { $dargs += " --spec-adaptive" }
# the REST call avoids that the CLI reads "--spec-type ..." as its own flags
$load = @{ model_name = $name; ctx_size = $CtxSize; llamacpp_args = $dargs; save_options = $true } | ConvertTo-Json
try {
    Invoke-RestMethod -Uri "$Api/load" -Method Post -ContentType "application/json" -Body $load -TimeoutSec 600 | Out-Null
} catch {
    Write-Host "Load failed: $_" -ForegroundColor Red
    Write-Host "vulkan_bin already points to the patched build; run lemonade-disable.ps1 to undo." -ForegroundColor Yellow
    exit 1
}

$cmd = (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'llama-server.exe' -and $_.CommandLine -like '*--model-draft*' } |
    Select-Object -First 1).CommandLine
if ($cmd -and $cmd.IndexOf($Bin, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
    Write-Host "OK: Inkling-2-Mini-Draft runs on the patched build with the drafter:" -ForegroundColor Green
    Write-Host $cmd
} else {
    Write-Host "Lemonade did not start the expected command line:" -ForegroundColor Yellow
    Write-Host $cmd
    exit 1
}
