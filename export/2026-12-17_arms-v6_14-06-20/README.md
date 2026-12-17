# Stage B arms-v6 result — 2026-12-17 14:06

Finished 15:53 HKT. Gate **not** met. The height floor no longer kills the episode, and the robot tips over instead of walking.

| Item | Value |
|---|---|
| Run | `x2-isaaclab-task-arms/logs/rsl_rl/x2_walk_arms/2026-12-17_14-06-20` |
| Final checkpoint | `iterations/model_11145.pt` |
| Base | `export/2026-12-16_arms-v4_18-23-33/iterations/model_9146.pt` |
| Command | `train.py --task walk --num_envs 4096 --max_iterations 2000 --headless --resume model_9146.pt` |
| Code | `1786163` |

## Final training numbers (iteration 11145)

- Mean episode length **315** (gate 900)
- Time-limit endings **0.063**
- `base_height` termination **0.000** (floor was lowered to 0.35 m)
- `bad_orientation` **0.938**
- `error_vel_xy` **0.150**, `error_vel_yaw` **0.098**
- `forward_progress` **0.073**, `stillness` **-0.351**
- `feet_clearance` 0.0013, `swing_knee` 0.0058

Iteration 9500 was longer: episode 543, time_out 0.60, bad_orientation 0.40. After that the policy tipped more often. A MuJoCo preview of `model_9900.pt` at command 0.3 m/s moved 0.75 m and fell at 2.9 s (`export/preview/arms-v6-model_9900-walk-0.3.mp4`). Full `eval_walk` and the pd-scale sweep were not run: episode length stayed under 700.

## How to reverse

`iterations/` has every save from `model_9150.pt` through `model_11145.pt`. `metrics.csv` is the scalar at those iterations. `model_9500.pt` is the longer-episode point before the tilt got worse.
