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

## 2026-12-16 Muse review of arms-v3 FAIL + arms-v4 plan (commits 70190d9, 2637c9e)
- arms-v3 judged FAIL against Stage B gate: final episode 212
  (gate >=900), base_height termination 0.967, swing_knee 0.003,
  feet_clearance 0.0003; eval_walk/MuJoCo correctly not run.
  Yaw fixed (error_vel_yaw 0.058 vs v4 0.5263); pelvis collapse
  is the remaining blocker. Episode plateaued ~160-215 from
  iter 6350 (metrics.csv), so model_7147.pt is a fair resume point.
- arms-v4 curriculum-easy APPROVED as next run: env_cfg verified
  against log (commands 0.1-0.35, standing 15%, alive 1.0,
  termination -10, height_floor -20, pelvis_drop -4,
  maintenance 2.0, swing_knee 0.5, clearance 1.5@0.06 m,
  air_time 1.0, stillness -1, forward 2, track 4, narrow DR,
  pushes +-0.1; no preserve_order). Watch: alive 1.0 + standing
  15% + stillness only -1 partially revives v1 stand-still risk;
  judge by forward_progress/stillness/error_vel_xy, not episode
  alone. Mid criterion stands: episode >400 and rising, else
  stop and report if stuck <250.
- Exact next instruction for Grok Build: git pull, then in
  x2-isaaclab-task-arms run
  python scripts\train.py --task walk --num_envs 4096
  --max_iterations 2000 --resume <export path>\model_7147.pt
  (load_optimizer=False already in train.py). Report mid log
  around +500 iterations; on finish run eval_walk 0.3/0.5 +
  MuJoCo arms replay pd-scale 0.8/1.0/1.2 only if training
  episode approaches 900; push results + every-50 iterations
  to export/ and log outcome here. Stage C stays closed.
- Reversal: arms-v4 base = export/2026-12-16_arms-v3_16-41-33/
  iterations/model_7147.pt at commit 70190d9; code at 2637c9e.

## 2026-12-16 Stage B arms-v4 — FAIL stand-still (commit c39848d)
- Run x2_walk_arms/2026-12-16_18-23-33, final model_9146.pt
  (export/2026-12-16_arms-v4_18-23-33/iterations/)
- Iter 9146: episode 866, time_out 0.72, base_height term 0.26
  (collapse largely fixed), but error_vel_xy 0.31,
  forward_progress 0.033, stillness -0.54, swing_knee 0.0003.
  Stays up, does not walk: v1 stand-still relapse as warned.
  eval/MuJoCo not run.

## 2026-12-17 Stage B arms-v5 forward-drive — NEXT (Grok Build)
- Base: export/.../iterations/model_9146.pt, 2000 iterations
- Keep anti-collapse (height_floor -20, pelvis_drop -4,
  maintenance 2.0, termination -10, narrow DR); restore drive:
  commands 0.2-0.45, standing 5%, alive 0.5, stillness -3,
  forward 4, track 6, swing_knee 1.0, clearance 2.0@0.08,
  air_time 1.5.
- Command: train.py --task walk --num_envs 4096
  --max_iterations 2000 --resume <path>\model_9146.pt
- Judge by forward_progress/stillness/error_vel_xy + episode;
  eval_walk 0.3/0.5 + MuJoCo pd 0.8/1.0/1.2 if episode >700
  AND forward_progress clearly up. Push export/ every-50.

## 2026-12-17 Stage B arms-v5 — FAIL collapse (commit d5a5b22)
- Final model_11145.pt episode 156, base_height term 0.987,
  forward_progress 0.114, stillness -0.055. Drive rose,
  pelvis collapse returned. Bug: alive 0.5 edit landed on
  X2StandEnvCfg; walk alive stayed 1.0. eval/MuJoCo not run.

## 2026-12-17 Stage B arms-v6 mc-rl set — NEXT (Grok Build)
- Base: arms-v4 model_9146.pt (stable stand), NOT arms-v5
  collapsed model_11145. 2000 iterations.
- Walk alive 0.15 (fixed in X2WalkEnvCfg), track std 0.316,
  termination floor 0.35, stillness -2, forward 3; keep
  anti-collapse height terms + arms-v5 drive commands.
- Command: train.py --task walk --num_envs 4096
  --max_iterations 2000 --headless --resume <path>\model_9146.pt
- Judge forward/stillness/error + episode; eval+MuJoCo if
  episode >700 with forward progress. Push export/ every-50.

## 2026-12-17 Stage B arms-v6 — FAIL tip-over (run 14-06-20)
- Base export/2026-12-16_arms-v4_18-23-33/iterations/model_9146.pt.
  Code 1786163. Run x2_walk_arms/2026-12-17_14-06-20,
  final model_11145.pt. 4096 envs, 2000 iters, ended 15:53 HKT.
- Walk weights as committed: alive 0.15, track std 0.316,
  height termination floor 0.35 m, forward 3, stillness -2,
  commands 0.2-0.45, standing 5%. Height penalty terms kept.
- Iter 11145: episode 314.85, time_out 0.0625,
  base_height 0.0000, bad_orientation 0.9377,
  error_vel_xy 0.1502, error_vel_yaw 0.0975,
  forward_progress 0.0728, stillness -0.3506,
  feet_clearance 0.0013, swing_knee 0.0058.
  Height deaths are gone. Episodes now tip over. Knees and
  clearance still do not move. Longer point was iter 9500:
  episode 543.47, time_out 0.6042, bad_orientation 0.3958.
- Preview only: model_9900 MuJoCo flat, command 0.3, fell at
  2.9 s after 0.75 m (export/preview/, not a gate).
  eval_walk and pd 0.8/1.0/1.2 not run (episode under 700).
- Reversal: export/2026-12-17_arms-v6_14-06-20/iterations/
  model_9150.pt through model_11145.pt, plus metrics.csv.
  model_9500.pt is the longer-episode save.
