#!/usr/bin/env python3
"""MuJoCo replay of the X2 v8 ONNX policy (visualization + Sim2Sim check).

Isaac Sim rendering is black on Li's PC (driver 621.47 vs validated
580.88), so this replays the exported policy in MuJoCo with the
official X2_URDF-v1.4.0 model (X2-Ultra.xml) and records an MP4.

Obs (256, arms version): base_lin_vel(3, base frame), base_ang_vel(3),
projected_gravity(3), velocity_command(3)=[0.3,0,0],
joint_pos_rel(19), joint_vel_rel(19), last_action(19),
height_scan(187 = 17x11 grid, 0.1 m, yaw-aligned to pelvis,
value = pelvis_z - ground_z - 0.5, clip [-1,1]).
Action (19): joint_target = default + 0.25*action, 50 Hz policy.
Physics substeps default to dt=0.001 (the MuJoCo XML native step;
explicit PD is more stable than at Isaac's 0.005 - use
--physics-dt 0.005 to reproduce the first replay exactly).
PD gains are the v8 training gains (guesses, not official AimDK);
--pd-scale 2.0 is a diagnostic only (zero-action stood 5 s at 2x
gains locally but fell at ~2.4 s at 1x, so effective stiffness /
contact mismatch is a prime Sim2Sim suspect).

Debug: --debug prints obs slices, action, targets and torques for
the first 10 policy steps. Standing test: --command 0.

WARNING: Sim2Sim parity risks - PD/contact model differences, joint
sign/order, height-scan grid ordering/convention. A good video is
encouraging, a bad one may be a parity bug, not a bad policy. This
is not proof of real-robot behaviour; never run on hardware from this.
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import mujoco

# Isaac Lab articulation order (preserve_order=False): verified on Li PC 2026-12-15.
# ARMS version: 19 joints, Isaac articulation order (shoulders at
# indices 11,12 pitch and 15,16 roll).
JOINTS = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_pitch_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_roll_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
]
DEFAULT_POS = np.array([-0.10, -0.10, 0, 0, 0, 0, 0, 0, 0,
                        0.20, 0.20, 0.20, 0.20, -0.10, -0.10,
                        0, 0, 0, 0], dtype=float)
STIFFNESS = np.array([200, 200, 150, 200, 200, 100, 200, 200, 100,
                      200, 200, 60, 60, 100, 100, 60, 60, 80, 80], dtype=float)
DAMPING = np.array([5, 5, 4, 5, 5, 3, 5, 5, 3,
                    5, 5, 2, 2, 3, 3, 2, 2, 2.5, 2.5], dtype=float)
# Arms/head default pose (held by PD, as in training).
ARM_DEFAULT = {"elbow": -0.30}  # shoulders policy-controlled now
def arm_pd(name):
    """Exact non-policy PD groups from robot_cfg.py."""
    if "shoulder_pitch" in name or "shoulder_roll" in name:
        return 60.0, 2.0
    if "shoulder_yaw" in name or "elbow" in name or "wrist_yaw" in name:
        return 50.0, 1.5
    return 20.0, 0.8  # wrist pitch/roll + head


FIRST_STEP_X = 0.40  # front face of first step; robot starts at origin


def stair_scene_xml(riser, tread=0.25, steps=6, width=1.2):
    boxes = []
    if riser == 0.0:
        steps = 0
    for i in range(steps):
        h = riser * (i + 1)
        cx = FIRST_STEP_X + tread * i + tread / 2
        boxes.append(
            f'<geom name="step_{i}" type="box" pos="{cx:.4f} 0 {h/2:.4f}" '
            f'size="{tread/2:.4f} {width/2:.4f} {h/2:.4f}" '
            f'rgba="0.55 0.55 0.6 1" friction="1.0 0.005 0.0001"/>')
    top = riser * steps
    lx = FIRST_STEP_X + tread * steps + 0.75
    if steps:
        boxes.append(
        f'<geom name="landing" type="box" pos="{lx:.4f} 0 {top/2:.4f}" '
        f'size="0.75 {width/2:.4f} {top/2:.4f}" rgba="0.45 0.5 0.55 1" '
        f'friction="1.0 0.005 0.0001"/>')
    return f"""<mujoco model="x2 mujoco replay">
  <include file="X2-Ultra.xml"/>
  <option timestep="0.005"/>
  <statistic center="0.4 0 0.6" extent="1.6"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0.9 0.9 0.9"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="200" elevation="-20" offwidth="640" offheight="360"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.3 0.52 0.63" rgb2="0.3 0.52 0.63" markrgb="1 1 1" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" friction="1.0 0.005 0.0001"/>
    {chr(10).join(boxes)}
  </worldbody>
</mujoco>
"""


def ground_height(x, riser, tread=0.25, steps=6):
    if x < FIRST_STEP_X:
        return 0.0
    i = int((x - FIRST_STEP_X) // tread)
    return riser * min(i + 1, steps)


def quat_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def height_scan(pelvis_pos, yaw, riser):
    # 17 (x: -0.8..0.8) x 11 (y: -0.5..0.5), row-major x outer.
    vals = []
    c, s = math.cos(yaw), math.sin(yaw)
    for gx in np.linspace(-0.8, 0.8, 17):
        for gy in np.linspace(-0.5, 0.5, 11):
            wx = pelvis_pos[0] + c * gx - s * gy
            # Analytic stair height along world x (stairs face +x).
            gz = ground_height(wx, riser)
            vals.append(float(np.clip(pelvis_pos[2] - gz - 0.5, -1, 1)))
    return np.array(vals, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=None, help="Exported v8 policy ONNX")
    ap.add_argument("--zero-action", action="store_true",
                    help="Ignore policy, hold default pose (scene test)")
    ap.add_argument("--model-dir", required=True,
                    help="Folder containing X2-Ultra.xml + meshes/ "
                         "(official X2_URDF-v1.4.0)")
    ap.add_argument("--riser", type=float, default=0.10,
                    choices=[0.0, 0.10, 0.13, 0.16])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--command", type=float, default=0.3)
    ap.add_argument("--output", default="x2-replay.mp4")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--debug", action="store_true",
                    help="Print obs slices/action/torque, first 10 steps")
    ap.add_argument("--physics-dt", type=float, default=0.001,
                    choices=[0.001, 0.0025, 0.005],
                    help="MuJoCo substep (policy stays 50 Hz)")
    ap.add_argument("--pd-scale", type=float, default=1.0,
                    help="Diagnostic PD gain multiplier (try 2.0)")
    ap.add_argument("--spawn-z", type=float, default=0.72,
                    help="Pelvis spawn height; 0.672 = feet just touching")
    args = ap.parse_args()

    session = None
    if not args.zero_action:
        if not args.onnx:
            sys.exit("Pass --onnx policy.onnx or --zero-action")
        try:
            import onnxruntime as ort
        except ImportError:
            sys.exit("onnxruntime missing. Install: "
                     "pip install onnxruntime imageio imageio-ffmpeg")
        session = ort.InferenceSession(
            args.onnx, providers=["CPUExecutionProvider"])

    model_dir = Path(args.model_dir)
    scene = model_dir / "replay_scene_generated.xml"
    scene.write_text(stair_scene_xml(args.riser))
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.opt.timestep = args.physics_dt
    substeps = int(round(0.02 / args.physics_dt))
    data = mujoco.MjData(model)

    # Actuator maps: name -> (aid, qpos adr, qvel adr, torque limit)
    act = {}
    for aid in range(model.nu):
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or "").removeprefix("motor_")
        jid = model.actuator_trnid[aid, 0]
        act[name] = (aid, model.jnt_qposadr[jid], model.jnt_dofadr[jid],
                     float(model.actuator_ctrlrange[aid, 1]))
    missing = [j for j in JOINTS if j not in act]
    if missing:
        sys.exit(f"Actuators not found in model: {missing}\n"
                 f"Available: {sorted(act)}")

    # Initial pose: pelvis 0.72 m, default joints.
    data.qpos[0:3] = [0.0, 0.0, args.spawn_z]
    data.qpos[3:7] = [1, 0, 0, 0]
    targets = {}
    for j, d in zip(JOINTS, DEFAULT_POS):
        data.qpos[act[j][1]] = d
        targets[j] = d
    for name, (aid, qa, va, lim) in act.items():
        if name in targets:
            continue
        val = 0.0
        for key, v in ARM_DEFAULT.items():
            if key in name:
                val = v
        data.qpos[qa] = val
        targets[name] = val
    mujoco.mj_forward(model, data)

    renderer = None
    frames = []
    if not args.no_video:
        renderer = mujoco.Renderer(model, height=360, width=640)
    camera = mujoco.MjvCamera()
    camera.distance = 2.6
    camera.azimuth = 140
    camera.elevation = -18

    last_action = np.zeros(19, dtype=np.float32)
    start_z = float(data.qpos[2])
    max_gain = 0.0
    max_dist = 0.0
    fell_at = None
    policy_steps = int(args.seconds * 50)

    for step in range(policy_steps):
        pos = data.qpos[0:3].copy()
        quat = data.qpos[3:7].copy()
        rot = quat_to_rot(quat)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        lin_vel_b = rot.T @ data.qvel[0:3]
        ang_vel_b = data.qvel[3:6].copy()  # free-joint ang vel, body-ish
        proj_grav = rot.T @ np.array([0.0, 0.0, -1.0])
        q = np.array([data.qpos[act[j][1]] for j in JOINTS])
        qd = np.array([data.qvel[act[j][2]] for j in JOINTS])
        obs = np.concatenate([
            lin_vel_b, ang_vel_b, proj_grav,
            [args.command, 0.0, 0.0],
            q - DEFAULT_POS, qd, last_action,
            height_scan(pos, yaw, args.riser),
        ]).astype(np.float32)
        assert obs.shape == (256,), obs.shape

        if args.zero_action:
            action = np.zeros(19, dtype=np.float32)
        else:
            action = session.run(None, {"obs": obs[None, :]})[0][0]
            action = np.clip(action, -1, 1).astype(np.float32)
        last_action = action
        for i, j in enumerate(JOINTS):
            targets[j] = DEFAULT_POS[i] + 0.25 * float(action[i])

        # Physics substeps per 50 Hz policy step.
        first_torques = None
        for sub in range(substeps):
            torques = {}
            for name, (aid, qa, va, lim) in act.items():
                if name in JOINTS:
                    i = JOINTS.index(name)
                    kp, kd = STIFFNESS[i], DAMPING[i]
                else:
                    kp, kd = arm_pd(name)
                kp, kd = kp * args.pd_scale, kd * args.pd_scale
                torque = kp * (targets[name] - data.qpos[qa]) \
                    - kd * data.qvel[va]
                data.ctrl[aid] = float(np.clip(torque, -lim, lim))
                torques[name] = float(data.ctrl[aid])
            if sub == 0:
                first_torques = torques
            mujoco.mj_step(model, data)
        if args.debug and step < 10:
            hs = obs[69:]
            print(f"[debug step {step}] pelvis={np.round(pos,3)} "
                  f"lin_vel_b={np.round(obs[0:3],3)} "
                  f"ang_vel_b={np.round(obs[3:6],3)} "
                  f"proj_grav={np.round(obs[6:9],3)} "
                  f"cmd={np.round(obs[9:12],3)}")
            print(f"  joint_pos_rel={np.round(obs[12:31],3)}")
            print(f"  joint_vel={np.round(obs[31:50],3)}")
            print(f"  last_action={np.round(obs[50:69],3)}")
            print(f"  height_scan min/mean/max="
                  f"{hs.min():.3f}/{hs.mean():.3f}/{hs.max():.3f} "
                  f"first11={np.round(hs[:11],3)}")
            print(f"  action={np.round(action,3)}")
            print(f"  targets={np.round([targets[j] for j in JOINTS],3)}")
            print(f"  torques={np.round([first_torques[j] for j in JOINTS],1)}")

        max_gain = max(max_gain, float(data.qpos[2]) - start_z)
        max_dist = max(max_dist, float(np.linalg.norm(data.qpos[0:2])))
        tilt = math.degrees(math.acos(
            float(np.clip((quat_to_rot(data.qpos[3:7]) @
                           np.array([0, 0, 1.0]))[2], -1, 1))))
        if fell_at is None and (data.qpos[2] < 0.35 or tilt > 60):
            fell_at = step / 50.0
            # Keep recording 1 s after fall, then stop.
            if step > 50:
                pass
        if renderer is not None and step % 2 == 0:  # 25 fps
            camera.lookat[:] = [data.qpos[0] + 0.3, 0, 0.5]
            renderer.update_scene(data, camera)
            frames.append(renderer.render())
        if fell_at is not None and step / 50.0 > fell_at + 1.0:
            break

    summary = (
        f"MUJOCO REPLAY SUMMARY riser={args.riser:.2f} m tread=0.25 m "
        f"command={args.command} m/s physics_dt={args.physics_dt} "
        f"pd_scale={args.pd_scale} spawn_z={args.spawn_z}\n"
        f"policy: {'zero-action' if args.zero_action else args.onnx}\n"
        f"survived_s: {fell_at if fell_at is not None else args.seconds}\n"
        f"max_height_gained_m: {max_gain:.3f}\n"
        f"max_distance_m: {max_dist:.2f}\n"
        f"final_pelvis_xyz: {[round(float(v),3) for v in data.qpos[0:3]]}\n")
    print(summary)
    Path("replay-summary.txt").write_text(summary, encoding="utf-8")

    if frames:
        try:
            import imageio.v2 as imageio
            imageio.mimsave(args.output, frames, fps=25)
            print(f"Video written: {os.path.abspath(args.output)} "
                  f"({len(frames)} frames)")
        except Exception as e:  # fallback: PNG frames
            outdir = Path("replay-frames")
            outdir.mkdir(exist_ok=True)
            try:
                import imageio.v2 as imageio
                for i, fr in enumerate(frames):
                    imageio.imwrite(outdir / f"frame_{i:04d}.png", fr)
                print(f"MP4 failed ({e}); PNG frames in {outdir.resolve()}")
            except Exception as e2:
                print(f"Video/PNG writing failed: {e} / {e2}")


if __name__ == "__main__":
    main()
