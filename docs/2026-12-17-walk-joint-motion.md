# Stage B flat walk: which X2 joints should move

Date: 2026-12-17. For Muse, for the **next** reward package.
Stage B is flat walking. Stairs stay closed. Nothing here goes on the real robot.

arms-v6 is training now from `logs\rsl_rl\x2_walk_arms\2026-12-17_14-06-20`.
That run must finish before any suggestion below is applied. Do not edit
`x2-isaaclab-task-arms/x2_stair/env_cfg.py`, `mdp.py`, rewards, weights, or
commands while it is running. This file is a note only.

Joint names and the nominal pose are from
`x2-isaaclab-task-arms/x2_stair/robot_cfg.py`. The policy commands 19 DoF:
`left/right_hip_pitch_joint`, `left/right_hip_roll_joint`,
`left/right_hip_yaw_joint`, `left/right_knee_joint`,
`left/right_ankle_pitch_joint`, `left/right_ankle_roll_joint`,
`waist_yaw_joint`, `waist_pitch_joint`, `waist_roll_joint`,
`left/right_shoulder_pitch_joint`, `left/right_shoulder_roll_joint`.
Knee flexion is positive. Nominal knee is 0.20 rad. Hip pitch negative
brings the thigh forward (default -0.10). Shoulder pitch default is 0.20.

## Reference videos

Two public clips, watched as frames. No video file was added to this repo.

1. **Introducing Natural Walking** (Figure)
   https://www.youtube.com/watch?v=z6KiwXT_yAM
   Side view of a flat-ground gait, about 8–20 s, labeled "V01 vs. V02
   Walking Comparison". This is the walk Stage B should look like.

2. **Introducing Unitree H1: Its First General-purpose Humanoid Robot| Embodied AI Price below $90k** (Unitree Robotics)
   https://www.youtube.com/watch?v=GtPs_ygfaEA
   Flat pavement. Around 30 s there is a side view of a fast walk or jog
   (on-screen text says the robot can run). Around 10–18 s the same clip
   shows a posed high-knee next to a person; that pose is not the gait.

### What the gait showed

Figure, side view, one step at a time:

- The swing thigh comes forward at the hip while the stance thigh stays
  back. The two legs are out of phase.
- The swing knee bends enough for the foot to clear the floor, on the
  order of a clear fold (visually in the same range as the existing
  0.6–0.9 rad band). The stance knee stays much straighter and holds
  the pelvis up. Both knees are never deep at once.
- The swing ankle lifts the toe. The stance ankle rocks the foot from
  contact toward toe-off. The foot does not stay flat and shuffle.
- Most of the step is one foot in the air. Both feet are down only
  briefly around foot strike. In this clip the legs swap in about a
  second.
- The arms swing in the sagittal plane, opposite the same-side leg:
  left leg forward goes with the right arm forward. The elbow stays
  bent at a nearly fixed angle. The arms stay close to the body.
- The torso and head stay upright. There is no forward pitch and no
  large side lean. Waist motion, if any, is a small twist against the
  pelvis, not a bend.

Unitree H1, side view around 30 s, is the same pattern at a faster
pace: stance leg extended, swing knee lifted, arms counter-swinging
fore and aft with the elbow angle held, torso upright. The knee lift
is higher than Figure's because this segment is a fast walk or jog.
Stage B at 0.3 m/s should follow the Figure amplitude, not the H1
high-knee pose from the earlier part of that clip.

## Joints that should move

Rough amplitudes are visual, mapped onto the X2 sign convention.
They are not new reward targets except where a target already exists.

| Joint | Phase | Rough amplitude |
| --- | --- | --- |
| `left_hip_pitch_joint`, `right_hip_pitch_joint` | Swing thigh forward, stance thigh back. Opposite legs. | Large. The thigh travels from behind the hip to in front of it. This is the joint that makes the step. |
| `left_knee_joint`, `right_knee_joint` | Swing only. | Flex from the 0.20 rad nominal into the existing 0.6–0.9 rad band while that foot is in the air, then return as the foot lands. |
| `left_ankle_pitch_joint`, `right_ankle_pitch_joint` | Swing toe-up, stance rocker. | Moderate, around the -0.10 default. Smaller than the hip swing. |
| `left_shoulder_pitch_joint`, `right_shoulder_pitch_joint` | Opposite the same-side leg, whole step. | Modest, a few tenths of a radian around the 0.20 default. The `arm_deviation` comment already treats a 0.3 rad swing as the normal size. |

Stance knee is not in that list. On the foot that is down,
`left_knee_joint` / `right_knee_joint` stay near 0.20 rad. Past
0.60 rad the existing `stance_knee` term is right to penalize:
that bend drops the pelvis.

## Joints that should stay quiet

Small balance corrections only. They should not carry the step.

- `left_hip_roll_joint`, `right_hip_roll_joint`: a small shift of
  the pelvis over the stance foot. No large abduction.
- `left_hip_yaw_joint`, `right_hip_yaw_joint`: a small heading
  correction. They should not yaw the robot in a circle.
- `left_ankle_roll_joint`, `right_ankle_roll_joint`: small lateral
  foot balance.
- `left_shoulder_roll_joint`, `right_shoulder_roll_joint`: stay near
  0. Arms stay by the sides. Flaring them out is a fall, not a swing.
- `waist_yaw_joint`: a few degrees against the hip-pitch split,
  matching the existing `waist_counter` cap of 0.05. A static twist
  with the legs together is not useful.
- `waist_pitch_joint`, `waist_roll_joint`: stay near 0. The torso
  stays upright. Pitching the waist forward is how the preview falls.

## Joints locked by PD

These are held at the default pose and are not in the 19-DoF policy.
Leave them locked for Stage B:

- `left_shoulder_yaw_joint`, `right_shoulder_yaw_joint` (default 0)
- `left_elbow_joint`, `right_elbow_joint` (default -0.30, a fixed bend)
- `left_wrist_yaw_joint`, `right_wrist_yaw_joint`,
  `left_wrist_pitch_joint`, `right_wrist_pitch_joint`,
  `left_wrist_roll_joint`, `right_wrist_roll_joint` (default 0)
- `head_*` joints (default 0)

The elbow stays at that fixed bend so the shoulder-pitch swing is a
simple counter-swing, which is what both reference clips do.

## Local preview this note is judging

`export/preview/arms-v6-model_9900-walk-0.3.mp4` is a MuJoCo replay of
in-progress `model_9900.pt`: flat ground, command 0.3 m/s, pd-scale 1.0.
It moved about 0.75 m and fell at 2.9 s. Pelvis ended near
xyz `[0.709, -0.23, 0.086]`.

Frames from that file:

- 0.0 s: standing, slight knee bend, arms down.
- 0.5–2.5 s: torso pitched forward, both knees deeply bent, feet
  staying under the body. There is no clean swing with one knee
  folded and the other leg tall. The arms go out to the sides
  instead of a fore-aft counter-swing.
- About 2.9 s: pitches over and falls. The clip ends with the robot
  on the ground, matching the 0.086 m pelvis height.

That matches the earlier record. `swing_knee` and `feet_clearance`
stayed near 0 (stiff knees, shuffle). arms-v4 stood still. arms-v5
`forward_progress` rose to 0.114 and 98.7% of episodes died on pelvis
height. Older MuJoCo replays showed stiff knees, torso sway, and
rightward circling. The y = -0.23 m ending is the same rightward drift.

The reference gait and this fall disagree on the knees and the torso.
The reference folds only the swing knee and keeps the pelvis up.
model_9900 bends both knees, pitches the torso, and collapses.

## For Muse

Apply this only in the **next** package, after arms-v6 has finished
and its log has been read. The weights below are what the running
walk config already has. They are listed so the next edit has a
baseline. They are not an instruction to touch the live file.

Running baseline (leave it alone until the run ends):
`swing_knee` 1.0 (band 0.20 / 0.60 / 0.90 / 1.30),
`stance_knee` -1.5 (limit 0.60),
`feet_clearance` 2.0 (target_height 0.08),
`feet_air_time` 1.5,
`arm_counter` 0.3 (cap 0.05),
`arm_deviation` -0.2,
`waist_counter` 0.15 (cap 0.05),
`torso_tilt` -1.5,
`flat_orientation` -4.0,
`lateral_vel` -4.0,
`yaw_rate_error` -3.0.
Stair terms `stair_progress`, `height_gain`, and `low_progress` are 0.

### Strengthen, only if finished v6 logs still show the old failure

If `swing_knee` and `feet_clearance` are still near 0, and a replay
still crouches with both knees bent:

- `swing_knee`. Suggestion: weight **2.0**. Why: 1.0 has already been
  on, and the term has stayed near 0 while the preview never puts the
  swing knee into the 0.6–0.9 band. Keep the band. The score must stay
  0 on a stance foot and 0 when no foot is swinging.
- `feet_clearance` and `feet_air_time`, together with `swing_knee`.
  Suggestion if they are still ~0: `feet_clearance` **3.0**, keep
  `target_height` **0.08**; `feet_air_time` **2.0** only if air time
  is still ~0. Why: Figure clears the foot by a few centimetres and
  holds it up for most of a one-second step. 0.08 m is that height.
  Raising the target toward the stair value (0.20) would ask for a
  march this walk does not use.

These three have to move together. A higher foot with a straight knee
is the shuffle the earlier runs already learned.

### Leave alone

- `stance_knee` at -1.5, limit 0.60. The support knee in both videos
  stays extended. model_9900 bends it and the pelvis ends at 0.086 m.
- `torso_tilt`, `flat_orientation`, and `ang_vel_xy`. Both videos keep
  the torso upright. The preview falls by pitching forward.
- `base_height_maintenance`, `height_floor`, and `pelvis_drop`. The
  fall is a height collapse. Swing-knee flexion has to come from
  `swing_knee`, not from relaxing the height terms.
- `lateral_vel`, `yaw_rate_error`, and `track_ang_vel_z`. The pelvis
  finished 0.23 m to the side, which is the old rightward circle.
- `arm_counter` at 0.3 with `arm_deviation` at -0.2. That pair is the
  modest shoulder-pitch counter-swing, and it already taxes shoulder
  roll away from 0. A larger `arm_counter` will fight `arm_deviation`
  and the upright terms.
- `waist_counter` at 0.15. Small `waist_yaw_joint` only. Do not add a
  term that swings `waist_pitch_joint` or `waist_roll_joint`.
- `forward_progress`, `track_lin_vel_xy`, and `stillness`. The preview
  already traveled about 0.75 m. More forward pay will not create a step.
- `single_support` (0.8) and `double_support` (-0.2). The reference
  is mostly one foot down, with a short double-support around foot
  strike. The `double_support` comment already says the weight must
  stay small.
- `base_velocity` ranges: lin_vel_x (0.2, 0.45), lin_vel_y (-0.05, 0.05),
  ang_vel_z (-0.15, 0.15). Keep the 0.3 m/s class command. Do not open
  lateral or yaw commands until the step is straight.

### Do not turn on yet

- `stair_progress`, `height_gain`, `low_progress`. Stairs are closed.
- `feet_clearance` target_height 0.20. That value is for a stair edge.
- Any reward on shoulder yaw, elbow, wrist, or head. Those stay PD-locked.
- A hip-roll swing, a hip-yaw swing, or a waist pitch/roll swing.

## 给 Muse

平地一步里要动的是左右 `hip_pitch`（摆动腿向前、支撑腿向后）、摆动期的 `knee`（约 0.6–0.9 rad，支撑腿停在约 0.20 rad、不要超过 0.60）、`ankle_pitch`，以及小幅反向的 `shoulder_pitch`。`hip_roll`、`hip_yaw`、`ankle_roll`、`shoulder_roll`、`waist_pitch`、`waist_roll` 保持安静，`waist_yaw` 只做几度反向转动。肩偏航、肘、腕和头继续由 PD 锁住。本说明在本次提交的 `docs/2026-12-17-walk-joint-motion.md`。arms-v6（`2026-12-17_14-06-20`）结束前不要改正在跑的奖励，楼梯项不要打开。
