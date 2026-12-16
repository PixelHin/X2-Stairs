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

## 2026-12-16 Stage B arms-v4 curriculum-easy — NEXT (Grok Build)
- Base: export/.../iterations/model_7147.pt (resume, load_optimizer=False)
- Changes: commands 0.1-0.35 m/s, standing 15%, alive 1.0,
  termination -10, height_floor -20, pelvis_drop -4,
  maintenance 2.0, swing_knee 0.5, clearance 1.5@0.06 m,
  air_time 1.0, stillness -1, forward 2, track 4,
  narrow DR (friction 0.8-1.1, mass +-1, gains 0.9-1.1),
  pushes +-0.1. Rationale: collapse is the blocker; make task
  easier + anti-collapse stronger, gait shaping gentler.
- Command (in x2-isaaclab-task-arms after git pull):
  python scripts\train.py --task walk --num_envs 4096
  --max_iterations 2000 --resume <path>\model_7147.pt
- Then eval_walk 0.3/0.5 + MuJoCo arms replay; push results +
  every-50 iterations to export/ as before. Mid criterion:
  episode >400 and rising; if stuck <250, stop and report.
