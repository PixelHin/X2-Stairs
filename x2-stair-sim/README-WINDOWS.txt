X2 Ultra-N stair-ascent simulation - Windows instructions
==========================================================

Prerequisites: Python 3.10+ and Git installed and on PATH.

Honest status: standing balance works; the stair gait still FALLS
in simulation before completing one step (see README.md). The
default now caps outward hip roll (thigh flip) at 20 degrees during
the stair phase, which delays the fall and gets the lead heel onto
the tread, but it does not climb yet. Nothing here has been tested
on the real robot; do not run this gait on hardware.

1. Unzip this package and move the folder so the script is at:
     C:\x2-stair-sim\run_sim.py

2. Open PowerShell and set up (first time only):
     cd C:\x2-stair-sim
     git clone --depth 1 https://github.com/AgibotTech/agibot_x2_urdf.git
     python -m venv .venv
     .\.venv\Scripts\python.exe -m pip install -r requirements.txt

3. Run and watch the gait live in the MuJoCo viewer:
     .\.venv\Scripts\python.exe run_sim.py --model-dir agibot_x2_urdf\X2_URDF-v1.4.0 --riser 0.10 --steps 1 --gait --cycles 1 --viewer

   Or render a video instead of the viewer:
     .\.venv\Scripts\python.exe run_sim.py --model-dir agibot_x2_urdf\X2_URDF-v1.4.0 --riser 0.10 --steps 1 --gait --cycles 1 --video gait.mp4

4. Compare with the original (no hip-roll limit):
     .\.venv\Scripts\python.exe run_sim.py --model-dir agibot_x2_urdf\X2_URDF-v1.4.0 --riser 0.10 --steps 1 --gait --cycles 1 --hip-roll-limit-deg 0 --viewer

5. Other riser heights:
     .\.venv\Scripts\python.exe run_sim.py --model-dir agibot_x2_urdf\X2_URDF-v1.4.0 --riser 0.13 --steps 1 --gait --cycles 1 --viewer
     .\.venv\Scripts\python.exe run_sim.py --model-dir agibot_x2_urdf\X2_URDF-v1.4.0 --riser 0.16 --steps 1 --gait --cycles 1 --viewer

6. Standing-balance test only (no gait):
     .\.venv\Scripts\python.exe run_sim.py --model-dir agibot_x2_urdf\X2_URDF-v1.4.0 --riser 0.16 --steps 3 --seconds 5

7. Weight-transfer experiment (shift COM onto lead foot before
   trailing lift; still falls, see README.md):
     .\setup_and_run.ps1 -WeightShift 1.5 -Settle 2 -Viewer
   Or manually add: --weight-shift 1.5 --settle 2
