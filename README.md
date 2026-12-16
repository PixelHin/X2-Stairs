# Agibot X2 Ultra-N — Stair Ascent (Secondary Development)

Goal: add stair **ascent** beyond the official functions on the Agibot X2 Ultra-N.
Target stairs: riser height **10–16 cm**, tread depth **at least 25 cm**. Ascent only for now; descent is out of scope.

> Status (2026-12-15): simulation only. Nothing here has been tested on the real robot, and no policy from this repo should be run on hardware. Stair training is closed. The live line is v11: stand, then flat walk, then one 10 cm step, then the 5–16 cm ascent curriculum. Commands and reward notes are in `x2-isaaclab-task/README.md`.

## Training order

1. **Stage A stand — passed.** `model_250.pt` (run `2026-12-15_09-51-57`): Isaac survival 1.00, MuJoCo standing over 19 s.
2. **Stage B flat walk — current work, not passed.**
   - v1 `model_1749.pt` (run `2026-12-15_11-55-43`) survives 1000/1000 steps and moves 0.01 m in 20 s. Velocity error equals the command (0.30 and 0.50). The on-disk `eval-summary-walk-*.txt` files mark this `PASS` from a survival-only check. Current `eval_walk.py` also requires about 3 m at 0.3 m/s, 5 m at 0.5 m/s, and velocity error under 0.15. This checkpoint fails those gates.
   - v2 around iteration 2676 tracked velocity (`error_vel_xy` 0.039) with forward progress up, then fell (episode length ~138, `bad_orientation` ~0.80, swing clearance ~0). MuJoCo replay of `policy_walk_v2.onnx` lasted 2.26 s.
   - **Next step is Stage B v3.** Resume the v2 checkpoint from that walking regime (nearest save to iteration 2676: low velocity error, forward progress up, episodes still short). Do not resume `model_1749.pt`. Do not resume a later v2 file if its log has gone back to standing still.
3. **Stage C** is one fixed 10 cm step. **Stage D** is the inverted-pyramid curriculum (tread 0.25 m, riser 5–16 cm, platform at the bottom so walking outward is ascent). Both stay closed until Stage B passes the Isaac distance gate and MuJoCo walking over 10 s at pd-scale 0.8 / 1.0 / 1.2.

v4–v10 stair policies are closed. The v10 ONNX replay fell in 1.18 s with 0 m of height gained. Stair and height rewards stay at weight 0 until Stage B passes.

## Repository layout

| Folder | What it is |
|---|---|
| `x2-isaaclab-task/` | Main line: Isaac Lab RL (Stage A stand, Stage B flat walk, then stairs). Windows-native training. |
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

- Stage B v1 `model_1749.pt` (run `2026-12-15_11-55-43`): standing policy. The saved walk summaries are not a Stage B pass.
- v4/v5 stair checkpoints: ordinary pyramid stairs trained descent, not ascent.
- v6 `model_3498.pt` (run `2026-12-11_13-43-15`): termination used absolute world height on below-zero inverted terrain; every episode ended at step 1.
- v7–v10 stair checkpoints: stayed up or gained height by lunging. Do not resume them into stand, walk, or the next stair run.

Export rule: always pass the exact run folder or checkpoint file to `export_onnx.py`, never the `x2_stairs` root (it recursively picks the highest-numbered checkpoint, which could be the invalid v6 one).

## Safety

- Simulation success does not by itself prove real-robot safety.
- Before any hardware test: simulation gates passed, stable-frequency low-level control with an explicit safe exit pose, safety rope/harness, mats, enclosed area, emergency-stop operator, and restart from a 10 cm single step.
- Official AimDK RL example KP/KD values are simulation recipes and must be retuned before hardware.
