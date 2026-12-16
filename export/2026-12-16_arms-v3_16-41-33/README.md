# Stage B arms-v3 result — 2026-12-16

Finished 17:42 HKT. Gate **not** passed. Stairs stay closed.

| Item | Value |
|---|---|
| Run | `x2-isaaclab-task-arms/logs/rsl_rl/x2_walk_arms/2026-12-16_16-41-33` |
| Final checkpoint | `iterations/model_7147.pt` |
| Base | `base_model_6148_arms.pt` (surgery of v4 `model_6148.pt`, 15 → 19 DoF) |
| Command | `train.py --task walk --num_envs 4096 --max_iterations 1000 --resume model_6148_arms.pt` |
| Code | `x2-isaaclab-task-arms/` at the commit that added this folder |

## Final training numbers (iteration 7147)

- Mean episode length **212** (gate 900)
- `error_vel_xy` **0.078**, `error_vel_yaw` **0.058**
- Terminations: `base_height` **0.967**, `bad_orientation` **0.023**, `time_out` **0.015**
- `forward_progress` 0.089, `stillness` -0.104
- `swing_knee` 0.003, `feet_clearance` 0.0003, `com_stance` 0.0013, `pelvis_drop` -0.022

The policy still dies because the pelvis drops below 0.50 m. Yaw tracking improved. Swing-knee and foot clearance barely moved. `eval_walk` and the MuJoCo arms replay were not run; the training curve already misses the episode-length gate.

## How to reverse

`iterations/` has every save from `model_6150.pt` through `model_7147.pt` (every 50 iterations, plus the final file). `metrics.csv` is the scalar at those iterations. To roll back, check out this commit and resume the chosen `model_*.pt` with the code in `x2-isaaclab-task-arms/`.

Local copy of the same files also remains under `x2-isaaclab-task-arms/logs/rsl_rl/x2_walk_arms/2026-12-16_16-41-33/`.
