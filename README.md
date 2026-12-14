# Agibot X2 Ultra-N — Stair Ascent (Secondary Development)

Goal: add stair **ascent** beyond the official functions on the Agibot X2 Ultra-N.
Target stairs: riser height **10–16 cm**, tread depth **at least 25 cm**. Ascent only for now; descent is out of scope.

> Status (2026-12-14): simulation only. Nothing here has been tested on the real robot, and no policy from this repo should be run on hardware. The current Isaac Lab stair policy (v7, `model_3100.pt`) stays up on stair terrain in `check_run` (mean episode length 938/1000), but actual height gained is still pending `eval_stairs` verification at 0.10 / 0.13 / 0.16 m risers.

## Repository layout

| Folder | What it is |
|---|---|
| `x2-isaaclab-task/` | Main line: Isaac Lab RL training task (flat first, then stair curriculum). Windows-native training. |
| `x2-stair-sim/` | Earlier MuJoCo prototype (open-loop quasi-static gait). Kept for reference/comparison; it does not climb — single-support lateral balance was the blocker, which is why the project moved to RL. |
| `eval-logs/` | Local run outputs only. **Not committed** (excluded by `.gitignore`); important results are recorded in the checkpoint registry instead. |
| `agibot_x2_urdf/` | Official Agibot model, **not committed**. Source: official X2 URDF **v1.4.0** (`X2-Ultra_simple_collision.urdf`), matching the X2 Ultra-N (new version) nameplate. Re-download from Agibot and place it next to the task folder before converting to USD. |

## Environment

- Windows 11, Isaac Sim 5.1.0 + Isaac Lab v2.3.1 + Python 3.11 (conda env `env_isaaclab`), training natively on Windows.
- GPU: NVIDIA GeForce RTX 4080 Laptop, 12 GB VRAM — X2 training starts at 1024 envs.
- Deployment validation (later): WSL2 Ubuntu 22.04 + ROS 2 Humble + official AimDK `x2_rl_deploy` in MuJoCo, before any hardware consideration. Official AimDK provides ONNX deployment, not training; the policy is trained here and exported to ONNX.

## Checkpoints

Checkpoint files (`*.pt`, `*.onnx`), converted USD assets, logs and eval logs are **not** in git. Which checkpoint is usable, pending, or invalid is tracked in the checkpoint registry (`x2-checkpoint-registry.md`).

Known-invalid checkpoints — do not use or export:

- v4/v5 stair checkpoints: ordinary pyramid stairs trained descent, not ascent.
- v6 `model_3498.pt` (run `2026-12-11_13-43-15`): termination used absolute world height on below-zero inverted terrain; every episode ended at step 1.

Export rule: always pass the exact run folder or checkpoint file to `export_onnx.py`, never the `x2_stairs` root (it recursively picks the highest-numbered checkpoint, which could be the invalid v6 one).

## Safety

- Simulation success does not by itself prove real-robot safety.
- Before any hardware test: simulation gates passed, stable-frequency low-level control with an explicit safe exit pose, safety rope/harness, mats, enclosed area, emergency-stop operator, and restart from a 10 cm single step.
- Official AimDK RL example KP/KD values are simulation recipes and must be retuned before hardware.
