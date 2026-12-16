# X2 v8 helper: find the newest flat run, run check_run, print exact next commands.
# Safe to run while flat training is still going for a progress check.
# Do NOT start the printed stairs commands until flat training has stopped
# (Ctrl+C after a checkpoint, or it finished) and the gate below passes.

$ErrorActionPreference = "Continue"

$TaskDir   = "C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task"
$IsaacLab  = "C:\IsaacLab"
$FlatRoot  = Join-Path $IsaacLab "logs\rsl_rl\x2_flat"
$Python    = "C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe"
$CheckRun  = Join-Path $TaskDir "scripts\check_run.py"
$TrainPy   = Join-Path $TaskDir "scripts\train.py"

if (-not (Test-Path $Python))   { Write-Host "env_isaaclab python not found: $Python"; exit 1 }
if (-not (Test-Path $CheckRun)) { Write-Host "check_run.py not found: $CheckRun"; exit 1 }
if (-not (Test-Path $FlatRoot)) { Write-Host "Flat log root not found: $FlatRoot"; exit 1 }

$runs = Get-ChildItem -Path $FlatRoot -Directory |
    Where-Object { Get-ChildItem -Path $_.FullName -Filter "model_*.pt" -ErrorAction SilentlyContinue } |
    Sort-Object LastWriteTime -Descending

if (-not $runs) { Write-Host "No flat run with model_*.pt found under $FlatRoot"; exit 1 }

$run = $runs[0]
Write-Host "Newest flat run : $($run.FullName)"
Write-Host "Last modified   : $($run.LastWriteTime)"

# v8 flat training started 2026-12-14. An older newest run means v8 flat
# has not saved a checkpoint yet, and its checkpoint would be 57-dim.
if ($run.LastWriteTime -lt (Get-Date "2026-12-14")) {
    Write-Host ""
    Write-Host "WARNING: newest flat run predates 2026-12-14, so it is NOT a v8"
    Write-Host "244-dim checkpoint. Do not resume stairs from it."
    exit 2
}

$ckpts = Get-ChildItem -Path $run.FullName -Filter "model_*.pt" |
    Sort-Object { [int]($_.BaseName -replace "model_", "") }
$latest = $ckpts[-1]
Write-Host "Latest ckpt     : $($latest.FullName)"
Write-Host ""
Write-Host "=== check_run.py ==="
& $Python $CheckRun $run.FullName

Write-Host ""
Write-Host "=== Decision ==="
Write-Host "Gate (README): mean episode length >= 500/1000 -> stairs resume is sensible."
Write-Host "200-500: borderline, more flat iterations may pay off."
Write-Host "< 200: not ready. Paste the check_run output back for analysis."
Write-Host "If training is still running and the gate already passes at a saved"
Write-Host "checkpoint, Ctrl+C loses only progress since that checkpoint."
Write-Host ""
Write-Host "=== Next: stairs smoke test (only after flat training stopped) ==="
Write-Host "Run in cmd, (env_isaaclab) active:"
Write-Host "set PYTHONPATH=$TaskDir"
Write-Host "cd $IsaacLab"
Write-Host "isaaclab.bat -p `"$TrainPy`" --task stairs --headless --num_envs 2048 --max_iterations 10 --resume `"$($latest.FullName)`""
Write-Host ""
Write-Host "2048 envs = double samples per iteration, not automatically half the"
Write-Host "wall time. Compare steps/s and iteration time with the 1024-env flat"
Write-Host "smoke test (10789 steps/s, 2.28 s/iter). Keep 2048 only if steps/s is"
Write-Host "clearly higher and VRAM fits; on CUDA OOM or no gain, use 1024:"
Write-Host "isaaclab.bat -p `"$TrainPy`" --task stairs --headless --num_envs 1024 --max_iterations 10 --resume `"$($latest.FullName)`""
Write-Host ""
Write-Host "Smoke pass = mean episode length is not 1 and base_height termination"
Write-Host "is not 1.000. Then long stairs training (same num_envs that passed):"
Write-Host "isaaclab.bat -p `"$TrainPy`" --task stairs --headless --num_envs <2048-or-1024> --max_iterations 2000 --resume `"$($latest.FullName)`""
Write-Host ""
Write-Host "During stairs training watch Episode_Reward/height_gain:"
Write-Host "staying at 0.0000 means it is still avoiding the stairs (v7 failure)."
Write-Host "Paste the last ~30 lines back and the checkpoint registry will be updated."
