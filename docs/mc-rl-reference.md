# AgibotTech/mc-rl reference notes (2026-12-17)

Official X2 locomotion RL, Apache-2.0, released 2026-12-16.
29-DoF (lx2501/T2.5), URDF v1.3.0 lineage, Isaac Lab 2.3.2,
rsl_rl 5.0.1, MuJoCo Sim2Sim, ROS 2 deploy, shipped policy.onnx
claimed on-robot validated. Flat velocity tracking only: no
stairs, no height scan. Weights NOT compatible with our
Ultra-N v1.4.0 19-DoF policy; do not deploy their ONNX.

## What helps us (Stage B stand-still / collapse)
1. alive weight only 0.15 (ours 0.5-1.0 paid standing still).
2. track_lin_vel_xy std sqrt(0.1)=0.316 tight kernel, comment:
   "tight std penalizes low-speed standstill (no free reward)".
   Tracking weight 1.0, no stillness/forward_progress hacks.
3. base_height_l2 weight -10 target 0.68 m: one strong height
   term instead of our stacked floor/drop/maintenance.
4. feet_gait phase reward 0.5 (period 0.8 s, offset [0,0.5],
   threshold 0.55): explicit alternating gait clock, replaces
   our swing_knee/clearance/air_time shaping stack.
5. lin_vel_cmd_levels curriculum: command range grows with
   performance (init +-0.1, limit lin_x +-1.0); terrain_levels_vel.
6. Termination base_height minimum 0.3 m (ours 0.50): lets the
   robot crouch/recover instead of dying at 0.50.
7. joint_deviation L1: arms -0.3, waist -1, hip roll/yaw -1.
8. feet_slide -0.2, clearance tanh target 0.1 std 0.05.
9. Single-source joint_gains.yaml for train/Sim2Sim/deploy;
   rl_gains is a sim recipe, not hardware-identified.
10. IMU pitch-bias DR obs (projected_gravity_with_bias).

## Plan
- arms-v5 (already pushed) runs first.
- If arms-v5 still stands still or collapses, arms-v6 adopts
  1+2+3+4+6 (alive 0.15, tight tracking std, single height
  term, gait-phase reward, termination floor 0.35) before
  more ad-hoc reward stacking.
- Later: joint_gains single-source + deploy safety notes
  (hoist, estop, gravity pitch limit) for Stage C/D deploy.
