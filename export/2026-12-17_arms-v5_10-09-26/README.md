# Stage B arms-v5 result — 2026-12-17 10:09

Finished 12:03 HKT. Gate **not** met. Forward drive rose a little, and the pelvis collapse came back.

| Item | Value |
|---|---|
| Run | `x2-isaaclab-task-arms/logs/rsl_rl/x2_walk_arms/2026-12-17_10-09-26` |
| Final checkpoint | `iterations/model_11145.pt` |
| Base | `export/2026-12-16_arms-v4_18-23-33/iterations/model_9146.pt` |
| Command | `train.py --task walk --num_envs 4096 --max_iterations 2000 --headless --resume model_9146.pt` |
| Code | `aef8770` |

## Final training numbers (iteration 11145)

- Mean episode length **156** (gate 900)
- Time-limit endings **0.0007**
- `base_height` termination **0.987** (arms-v4 was 0.26)
- `bad_orientation` **0.031**
- `error_vel_xy` **0.062**, `error_vel_yaw` **0.066** (short episodes, not a 20 s walk)
- `forward_progress` **0.114** (arms-v4 was 0.033), `stillness` **-0.055** (arms-v4 was -0.54)
- `feet_clearance` 0.0010, `swing_knee` 0.0075

The walk config kept `alive` at 1.0. The log asked for 0.5, and that edit was applied on `X2StandEnvCfg` instead. `eval_walk` and the MuJoCo arms replay were not run: episode length stayed near 156, below the 700 bar in the arms-v5 instruction.

## How to reverse

`iterations/` has every save from `model_9150.pt` through `model_11145.pt`. `metrics.csv` is the scalar at those iterations. Check out this commit and resume the chosen file with `x2-isaaclab-task-arms/`.
