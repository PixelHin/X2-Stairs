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

## 2026-12-16 Stage B arms-v3 — RUNNING
- Base: model_6148.pt -> surgery -> model_6148_arms.pt (19 DoF)
- Command: train.py --task walk --num_envs 4096
  --max_iterations 1000 --resume model_6148_arms.pt
  (folder x2-isaaclab-task-arms, started 16:43 HKT)
- Iter 6158/7148: ep 79.95, error_vel_yaw 0.0955,
  base_height termination 0.9943. Outcome pending.

## 2026-12-16 Stage B arms-v3 — FAIL (commit 70190d9)
- Run x2_walk_arms/2026-12-16_16-41-33, final model_7147.pt
  (export/2026-12-16_arms-v3_16-41-33/iterations/, every 50)
- Iter 7147: episode 212, base_height term 0.967,
  error_vel_xy 0.078, error_vel_yaw 0.058, swing_knee 0.003,
  feet_clearance 0.0003. Yaw fixed; pelvis collapse remains;
  swing/clearance barely moved. eval/MuJoCo not run (gate missed).

## 2026-12-16 Stage B arms-v4 curriculum-easy — FINISHED, gate not met
- Base: export/2026-12-16_arms-v3_16-41-33/iterations/model_7147.pt
  (load_optimizer=False). Run x2_walk_arms/2026-12-16_18-23-33,
  final model_9146.pt. 4096 envs, 2000 iterations, ended 19:57 HKT.
- Iter 9146: episode 865.70, time_out 0.7228,
  base_height termination 0.2564, bad_orientation 0.0226,
  error_vel_xy 0.3086, error_vel_yaw 0.1338,
  forward_progress 0.0327, stillness -0.5380,
  feet_clearance 0.0001, swing_knee 0.0003.
- Collapse improved (base_height term 0.97 -> 0.26) and most episodes
  now reach the time limit. Forward progress stayed near zero and
  stillness stayed largely negative: it stays up by not walking.
  Velocity error 0.31 misses the 0.15 gate. eval/MuJoCo not run.
- Reversal: export/2026-12-16_arms-v4_18-23-33/iterations/model_<iter>.pt
  every 50 iterations through model_9146.pt. metrics.csv has the scalars.
