# Collaboration protocol — Muse + Grok Build

Repo: PixelHin/X2-Stairs (source of truth from 2026-12-16)
Goal: Agibot X2 Ultra-N stair ascent (risers 10-16 cm, tread >= 25 cm), staged:
A stand -> B walk -> C single step 5->16 cm -> D continuous stairs.
Each stage must pass Isaac + MuJoCo dual gate before the next.
Nothing on real hardware until simulation gates pass.

## Roles
- Muse (軟精軟精): analysis, reward/package design, checkpoint registry,
  judging logs/eval/video, pushing code + records to GitHub.
- Grok Build (on Li's Windows PC): pull latest, run training/eval/replay
  exactly as instructed in the latest commit / ITERATION_LOG entry,
  push results back (logs summary, eval summaries, checkpoint metadata).
  Do not change rewards, weights, or commands without recording why in
  ITERATION_LOG.md.
- Li: final decisions, hardware, visual judgement.

## Rules
1. Every update is a commit. No silent local-only changes.
2. Every training run gets an ITERATION_LOG.md entry BEFORE it starts
   (intent, base checkpoint, exact command, iterations, envs) and an
   outcome entry after (final log numbers, eval, video observation,
   checkpoint path, commit SHA). This is the reversal record: any run
   can be rolled back to its base checkpoint + commit.
3. Checkpoints (*.pt/*.onnx) stay out of git (see .gitignore); record
   exact local path + run folder + iteration in the log instead.
4. Exact checkpoint file paths always; never recursive latest search.
5. Joint order is Isaac articulation order (preserve_order=False,
   left/right interleaved with waist). Do not add preserve_order.
6. Stage B gate: eval_walk survival >=0.90, episode >=900,
   forward >=3 m @0.3 / >=5 m @0.5, vel error <0.15, plus MuJoCo
   walking >10 s at pd-scale 0.8/1.0/1.2. Survival alone never passes.
7. Results pushed by Grok Build go in results/ (eval summaries, log
   excerpts) with run folder name in filename.

## Current state (2026-12-17 12:03 HKT)
- Stage A stand: PASS (model_250.pt).
- Stage B walk: NOT passed.
- arms-v5 FINISHED. Run x2_walk_arms/2026-12-17_10-09-26/model_11145.pt.
  Episode 156, time_out 0.0007, base_height termination 0.987,
  error_vel_xy 0.062, forward_progress 0.114, stillness -0.055.
  Forward drive rose from arms-v4 and the pelvis collapse returned.
  Walk alive weight stayed 1.0; the logged 0.5 edit is on the stand config.
  Checkpoints are in export/2026-12-17_arms-v5_10-09-26/iterations/.
  Eval and MuJoCo replay not run (episode below 700).
  Next: Muse reads that README and pushes the next package.
