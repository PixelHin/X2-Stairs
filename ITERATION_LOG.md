# Iteration log (reversal record)

Format per run: date, stage/version, base checkpoint, exact command,
iterations/envs, outcome numbers, eval, decision, commit SHA.
To reverse: check out the commit, resume from the base checkpoint.

## 2026-12-15 Stage A stand — PASS
- Base: v8 flat model_100.pt. Run 2026-12-15_09-51-57/model_250.pt
- eval_stand survival 1.00, drift median 0.071 m; MuJoCo stand 19+ s pd 1.0.

## 2026-12-15 Stage B v1 — stand still, FAIL
- Run x2_walk/2026-12-15_11-55-43/model_1749.pt, ep 965.72
- eval forward 0.01/0.00 m over 20 s. Learned to stand still.

## 2026-12-15 Stage B v2 — walks, tilts, FAIL
- Iter 2676: error_vel_xy 0.0391, ep 137.69, bad_orientation 0.8033.

## 2026-12-15 Stage B v3 — upright, vertical collapse, FAIL
- Iter 3582/4650: ep 177.98, bad_orientation 0.0126,
  base_height termination 0.9912.

## 2026-12-16 Stage B v4 (pelvis_drop/stance_knee) — FAIL eval
- Run x2_walk/2026-12-16_09-28-16/model_6148.pt, training ep 624.31
- eval 0.3: survival 0, ep 134, forward 0.57 m, lateral 0.380 m
- eval 0.5: survival 0, ep 81, forward 0.55 m
- MuJoCo: stiff knees, rightward circling (Li observation).

## 2026-12-16 Stage B arms-v3 — FINISHED, gate FAIL
- Base: model_6148.pt -> surgery -> model_6148_arms.pt (19 DoF)
- Command: train.py --task walk --num_envs 4096
  --max_iterations 1000 --resume model_6148_arms.pt
  (folder x2-isaaclab-task-arms, started 16:43 HKT, ended 17:42 HKT)
- Final iter 7147. Mean episode length 212.45.
  error_vel_xy 0.0781, error_vel_yaw 0.0575.
  base_height termination 0.9672, bad_orientation 0.0226, time_out 0.0150.
  forward_progress 0.0894, stillness -0.1036, swing_knee 0.0030,
  feet_clearance 0.0003, pelvis_drop -0.0222, com_stance 0.0013.
- Eval: not run. Training numbers already miss episode >= 900 and
  show the pelvis-drop termination still dominates.
- Reversal: export/2026-12-16_arms-v3_16-41-33/iterations/model_<iter>.pt
  every 50 iterations from 6150 through 7147, plus base_model_6148_arms.pt.
  metrics.csv has the scalar at each saved iteration.
  Code: x2-isaaclab-task-arms/ at this commit.
