# X2 Ultra-N stair simulation - Windows setup and run
# Usage (PowerShell, from this folder):
#   powershell -ExecutionPolicy Bypass -File .\setup_and_run.ps1
# Optional: -Riser 0.16 -Cycles 3 -Viewer
param(
    [double]$Riser = 0.10,
    [int]$Cycles = 1,
    [switch]$Viewer,
    [switch]$Standing,
    [double]$StepExtra = 0.0,
    [switch]$Segmented,
    [double]$SegScale = 1.0,
    [double]$WeightShift = 1.0,
    [double]$Settle = 0.0
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Clone the official model repo if missing
if (-not (Test-Path "agibot_x2_urdf\X2_URDF-v1.4.0\X2-Ultra.xml")) {
    Write-Host "Cloning official AgibotTech/agibot_x2_urdf ..."
    git clone --depth 1 https://github.com/AgibotTech/agibot_x2_urdf.git
}

# 2. Create local venv and install dependencies
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating .venv ..."
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Run the stair gait test (or standing test with -Standing)
$modelDir = "agibot_x2_urdf\X2_URDF-v1.4.0"
$segArgs = @()
if ($Segmented) { $segArgs = @("--segmented", "--seg-scale", $SegScale) }
if ($Standing) {
    & .\.venv\Scripts\python.exe run_sim.py --model-dir $modelDir --riser $Riser --steps 3 --seconds 5
} elseif ($Viewer) {
    & .\.venv\Scripts\python.exe run_sim.py --model-dir $modelDir --riser $Riser --steps 3 --gait --cycles $Cycles --step-extra $StepExtra --weight-shift $WeightShift --settle $Settle @segArgs --viewer
} else {
    & .\.venv\Scripts\python.exe run_sim.py --model-dir $modelDir --riser $Riser --steps 3 --gait --cycles $Cycles --step-extra $StepExtra --weight-shift $WeightShift --settle $Settle @segArgs --video gait.mp4
    Write-Host "Video saved to gait.mp4 (open it to watch the result)."
}
