<#
.SYNOPSIS
  One-click acceptance check for the Agibot X2 v7 stair training run.

.DESCRIPTION
  Run this from a PowerShell prompt where the env_isaaclab conda
  environment is active, AFTER training has finished or been stopped
  (do not run it while training is using the GPU).

  It deliberately:
    * picks the newest run folder under x2_stairs, but always excludes
      the invalid v6 run 2026-12-11_13-43-15 (model_3498.pt);
    * prints the exact checkpoint it found, so nothing is chosen silently;
    * runs check_run.py on that exact folder;
    * then runs eval_stairs.py at riser heights 0.10 / 0.13 / 0.16 m;
    * saves everything to a timestamped log you can paste back.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\check-v7-stairs.ps1

.EXAMPLE
  # Only the quick check_run gate, skip the three eval runs:
  powershell -ExecutionPolicy Bypass -File .\check-v7-stairs.ps1 -SkipEval
#>
param(
    [switch]$SkipEval,
    [string]$StairsRoot = "C:\IsaacLab\logs\rsl_rl\x2_stairs",
    [string]$TaskDir    = "C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task",
    [string]$IsaacLabDir = "C:\IsaacLab"
)

$ErrorActionPreference = "Continue"
$InvalidRun = "2026-12-11_13-43-15"   # v6 run: episode length 1/1000, never use

if (-not (Test-Path $StairsRoot)) {
    Write-Host "Stairs log folder not found: $StairsRoot" -ForegroundColor Red
    exit 1
}

$run = Get-ChildItem $StairsRoot -Directory |
    Where-Object { $_.Name -ne $InvalidRun } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if (-not $run) {
    Write-Host "No run folder other than the invalid v6 run was found." -ForegroundColor Red
    exit 1
}

$ckpt = Get-ChildItem $run.FullName -Filter "model_*.pt" |
    Sort-Object { [int]($_.BaseName -replace "model_", "") } -Descending |
    Select-Object -First 1

if (-not $ckpt) {
    Write-Host "No model_*.pt checkpoint in $($run.FullName)" -ForegroundColor Red
    exit 1
}

$logDir = Join-Path (Split-Path $TaskDir -Parent) "eval-logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ("v7-check-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".txt")

function Log([string]$text) {
    $text | Tee-Object -FilePath $log -Append
}

Log "Run folder : $($run.FullName)"
Log "Checkpoint : $($ckpt.FullName)"
Log "Excluded   : invalid v6 run $InvalidRun (model_3498.pt)"
Log ""

$CondaEnv = "C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab"
$env:PATH = "$CondaEnv;$CondaEnv\Scripts;$CondaEnv\Library\bin;" + $env:PATH
$env:CONDA_DEFAULT_ENV = "env_isaaclab"
$env:PYTHONPATH = $TaskDir
Log "Python     : $CondaEnv\python.exe"
Set-Location $IsaacLabDir

Log "=== check_run.py ==="
& "$CondaEnv\python.exe" (Join-Path $TaskDir "scripts\check_run.py") $run.FullName 2>&1 |
    Tee-Object -FilePath $log -Append
Log "check_run exit code: $LASTEXITCODE"
Log ""

if (-not $SkipEval) {
    $evalScript = Join-Path $TaskDir "scripts\eval_stairs.py"
    if (-not (Test-Path $evalScript)) {
        Log "eval_stairs.py not found at $evalScript"
        Log "Copy it into x2-isaaclab-task\scripts\ first, then re-run."
    } else {
        foreach ($riser in @("0.10", "0.13", "0.16")) {
            Log "=== eval_stairs.py --riser $riser ==="
            & "$CondaEnv\python.exe" $evalScript `
                --checkpoint $run.FullName --riser $riser --headless 2>&1 |
                Tee-Object -FilePath $log -Append
            Log "eval riser $riser exit code: $LASTEXITCODE"
            Log ""
        }
    }
}

Log "Done. Full log saved to: $log"
Write-Host ""
Write-Host "Paste the contents of $log back for analysis." -ForegroundColor Green
