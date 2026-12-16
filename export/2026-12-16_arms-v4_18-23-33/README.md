# Stage B arms-v4 result — 2026-12-16 18:23

Finished 19:57 HKT. Gate **not** met. The robot stays up and does not walk.

| Item | Value |
|---|---|
| Run | `x2-isaaclab-task-arms/logs/rsl_rl/x2_walk_arms/2026-12-16_18-23-33` |
| Final checkpoint | `iterations/model_9146.pt` |
| Base | `export/2026-12-16_arms-v3_16-41-33/iterations/model_7147.pt` |
| Command | `train.py --task walk --num_envs 4096 --max_iterations 2000 --resume model_7147.pt` |

## Final training numbers (iteration 9146)

- Mean episode length **866** (gate 900)
- Time-limit endings **0.72** (was 0.015 on arms-v3)
- `base_height` termination **0.26** (was 0.97)
- `error_vel_xy` **0.31** (gate under 0.15), `error_vel_yaw` **0.13**
- `forward_progress` **0.033**, `stillness` **-0.54**
- `feet_clearance` 0.0001, `swing_knee` 0.0003

Pelvis collapse is much less common. The surviving policy is taxed heavily for standing still and earns almost no forward progress, so it is not a walking gait. `eval_walk` and the MuJoCo arms replay were not run.

## How to reverse

`iterations/` has every save through `model_9146.pt`. `metrics.csv` is the scalar at those iterations. Check out this commit and resume the chosen file with `x2-isaaclab-task-arms/`.
