#!/usr/bin/env python3
"""X2 Ultra stair-climbing simulation harness (prototype).

Generates a MuJoCo stair scene around the official X2 Ultra model,
holds a standing pose with a PD + gravity-compensation controller,
and reports stability metrics. This is a test harness / starting point,
not a finished stair-climbing policy.
"""
import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np


def stair_scene_xml(riser: float, tread: float, steps: int, width: float = 1.0,
                    model_file: str = "X2-Ultra.xml") -> str:
    boxes = []
    for i in range(steps):
        height = riser * (i + 1)
        # First step front face at x=0.40 m; robot starts at origin facing +x.
        cx = 0.40 + tread * i + tread / 2
        boxes.append(
            f'<geom name="step_{i}" type="box" '
            f'pos="{cx:.4f} 0 {height/2:.4f}" '
            f'size="{tread/2:.4f} {width/2:.4f} {height/2:.4f}" '
            f'rgba="0.55 0.55 0.6 1" friction="1.0 0.005 0.0001"/>'
        )
    # Landing platform after the last step.
    top = riser * steps
    lx = 0.40 + tread * steps + 0.5
    boxes.append(
        f'<geom name="landing" type="box" pos="{lx:.4f} 0 {top/2:.4f}" '
        f'size="0.5 {width/2:.4f} {top/2:.4f}" rgba="0.45 0.5 0.55 1" '
        f'friction="1.0 0.005 0.0001"/>'
    )
    return f"""<mujoco model="x2 stair scene">
  <include file="{model_file}"/>
  <statistic center="0.4 0 0.6" extent="1.6"/>
  <visual>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.2 0.2 0.2" specular="0.9 0.9 0.9"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="200" elevation="-20"/>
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


def joint_maps(model):
    """Return actuator index -> (qpos index, qvel index, torque limit)."""
    out = []
    for aid in range(model.nu):
        jid = model.actuator_trnid[aid, 0]
        out.append((model.jnt_qposadr[jid], model.jnt_dofadr[jid],
                    float(model.actuator_ctrlrange[aid, 1])))
    return out


def run(model_dir: Path, riser: float, tread: float, steps: int,
        seconds: float, render: Path | None,
        model_file: str = "X2-Ultra.xml", gait_mode: bool = False,
        cycles: int = 1, viewer: bool = False, step_extra: float = 0.0,
        segmented: bool = False, seg_scale: float = 1.0,
        hip_roll_limit_deg: float | None = 20.0, hip_roll_scale: float = 1.0,
        hip_roll_bal_scale: float = 1.0,
        foot_width: float | None = None,
        hip_roll_after: float = 14.8, weight_shift: float = 1.0,
        settle: float = 0.0, capture_lead: bool = False,
        forward_shift: float = 0.0) -> dict:
    scene = model_dir / "stair_scene_generated.xml"
    scene.write_text(stair_scene_xml(riser, tread, steps, model_file=model_file))
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    maps = joint_maps(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
             for i in range(model.nu)]
    idx = {n: i for i, n in enumerate(names)}

    gait = None
    if gait_mode:
        from gait import StairGait
        gait = StairGait(
            riser, cycles=cycles, step_extra=step_extra,
            segmented=segmented, seg_scale=seg_scale,
            hip_roll_limit=(math.radians(hip_roll_limit_deg)
                            if hip_roll_limit_deg else None),
            hip_roll_scale=hip_roll_scale,
            hip_roll_bal_scale=hip_roll_bal_scale,
            foot_width=foot_width, hip_roll_after=hip_roll_after,
            weight_shift=weight_shift, settle=settle,
            capture_lead=capture_lead,
            forward_shift=forward_shift)
        seconds = gait.total + 3.0
        kp, kd = gait.gains(names)
    else:
        kp = np.full(model.nu, 80.0)
        kd = np.full(model.nu, 4.0)
        for aid, name in enumerate(names):
            if any(k in name for k in ("hip", "knee")):
                kp[aid], kd[aid] = 350.0, 18.0
            elif "ankle" in name:
                kp[aid], kd[aid] = 160.0, 8.0
            elif "waist" in name:
                kp[aid], kd[aid] = 200.0, 10.0

    renderer = mujoco.Renderer(model, height=480, width=640) if render else None
    camera = None
    if renderer is not None:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.4, 0, 0.5]
        camera.distance = 2.2
        camera.azimuth = 140
        camera.elevation = -18
    frames = []
    max_tilt = 0.0
    min_pelvis_z = 9.9
    peak_torque = 0.0
    fell_at = None
    steps_total = int(seconds / model.opt.timestep)

    # Lead (left) foot placement tracking: heel/toe collision extents
    # relative to the ankle_roll body in the v1.4.0 model are
    # x=-0.070 m (heel) and x=+0.144 m (toe) when flat.
    lead_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                  'left_ankle_roll_link')
    step_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'step_0')
    heel_local = np.array([-0.070, 0.0, -0.068])
    toe_local = np.array([0.144, 0.0, -0.066])
    lead_max = None        # snapshot at max ankle x before falling
    lead_first_contact = None
    # Hip outward-flip tracking (left hip_roll + / right hip_roll -).
    def _qadr(jname):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        return model.jnt_qposadr[jid]
    hip_qa = {n: _qadr(n) for n in (
        'left_hip_roll_joint', 'right_hip_roll_joint',
        'left_hip_yaw_joint', 'right_hip_yaw_joint')}
    com_at_lift = None
    com_best_lateral = None  # min |com_y - lead_ankle_y| after lead plant
    hip_out = {'left_deg': -999.0, 'left_t_s': None,
               'right_deg': -999.0, 'right_t_s': None,
               'yaw_absmax_deg': 0.0}

    viewer_ctx = None
    if viewer:
        import importlib
        viewer_mod = importlib.import_module('mujoco.viewer')
        viewer_ctx = viewer_mod.launch_passive(model, data)
    try:
        for step in range(steps_total):
            t = step * model.opt.timestep
            if gait is not None:
                target = gait.joint_targets(t, names, idx, data.qpos[3:7],
                                            com=data.subtree_com[0],
                                            pelvis_vel=data.qvel[:3])
            else:
                w, x, y, z = data.qpos[3:7]
                pitch = math.atan2(2 * (w * y - z * x), 1 - 2 * (y * y + x * x))
                roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                target = np.zeros(model.nu)
                for i, name in enumerate(names):
                    if "ankle_pitch" in name:
                        target[i] = 1.0 * pitch
                    elif "ankle_roll" in name:
                        target[i] = -1.0 * roll
            q = np.array([data.qpos[m[0]] for m in maps])
            qd = np.array([data.qvel[m[1]] for m in maps])
            gravity = np.array([data.qfrc_bias[m[1]] for m in maps])
            ctrl = kp * (target - q) - kd * qd + gravity
            limits = np.array([m[2] for m in maps])
            data.ctrl[:] = np.clip(ctrl, -limits, limits)
            peak_torque = max(peak_torque, float(np.max(np.abs(data.ctrl))))
            mujoco.mj_step(model, data)
            quat = data.qpos[3:7]
            tilt = 2 * math.acos(min(1.0, abs(float(quat[0]))))
            max_tilt = max(max_tilt, tilt)
            min_pelvis_z = min(min_pelvis_z, float(data.qpos[2]))
            if fell_at is None and (tilt > 0.6 or data.qpos[2] < 0.40):
                fell_at = round(t, 2)
            if gait is not None and step % 10 == 0:
                com = data.subtree_com[0]
                la = data.xpos[lead_body]
                if t >= 19.0 and fell_at is None:
                    off = abs(float(com[1] - la[1]))
                    if com_best_lateral is None or off < com_best_lateral[1]:
                        com_best_lateral = (round(t, 2), round(off, 4))
                if (com_at_lift is None and gait.trailing_lift_time
                        and t >= gait.trailing_lift_time):
                    com_at_lift = {
                        't_s': round(t, 2),
                        'fell_before_lift': fell_at is not None,
                        'com_xyz': [round(float(v), 4) for v in com],
                        'lead_ankle_xyz': [round(float(v), 4) for v in la],
                        'com_minus_lead_xy': [round(float(com[0]-la[0]), 4),
                                              round(float(com[1]-la[1]), 4)],
                    }
            if gait is not None and fell_at is None:
                ldeg = math.degrees(data.qpos[hip_qa['left_hip_roll_joint']])
                rdeg = -math.degrees(data.qpos[hip_qa['right_hip_roll_joint']])
                if ldeg > hip_out['left_deg']:
                    hip_out['left_deg'] = round(ldeg, 1)
                    hip_out['left_t_s'] = round(t, 2)
                if rdeg > hip_out['right_deg']:
                    hip_out['right_deg'] = round(rdeg, 1)
                    hip_out['right_t_s'] = round(t, 2)
                hip_out['yaw_absmax_deg'] = round(max(
                    hip_out['yaw_absmax_deg'],
                    abs(math.degrees(data.qpos[hip_qa['left_hip_yaw_joint']])),
                    abs(math.degrees(data.qpos[hip_qa['right_hip_yaw_joint']]))), 1)
            if gait is not None and step % 10 == 0:
                rot = data.xmat[lead_body].reshape(3, 3)
                ankle = data.xpos[lead_body].copy()
                snap = {
                    't_s': round(t, 2),
                    'ankle_x_m': round(float(ankle[0]), 4),
                    'ankle_z_m': round(float(ankle[2]), 4),
                    'heel_x_m': round(float((ankle + rot @ heel_local)[0]), 4),
                    'toe_x_m': round(float((ankle + rot @ toe_local)[0]), 4),
                }
                if fell_at is None and (lead_max is None or
                        snap['ankle_x_m'] > lead_max['ankle_x_m']):
                    lead_max = snap
                if lead_first_contact is None and step_geom >= 0:
                    for ci in range(data.ncon):
                        con = data.contact[ci]
                        geoms = (con.geom1, con.geom2)
                        if step_geom in geoms and any(
                                model.geom_bodyid[g] == lead_body
                                for g in geoms):
                            lead_first_contact = snap
                            break
            if renderer is not None and step % 50 == 0:
                renderer.update_scene(data, camera=camera)
                frames.append(renderer.render().copy())
            if viewer_ctx is not None:
                if not viewer_ctx.is_running():
                    break
                if step % 20 == 0:
                    viewer_ctx.sync()
                    time.sleep(0.02)
    finally:
        if viewer_ctx is not None:
            viewer_ctx.close()

    if render is not None and frames:
        import imageio.v2 as imageio
        imageio.mimsave(render, frames, fps=20)

    result = {
        "mode": "gait" if gait_mode else "standing",
        "model_file": model_file, "riser_m": riser, "tread_m": tread,
        "steps": steps, "cycles": cycles if gait_mode else None,
        "step_extra_m": step_extra if gait_mode else None,
        "gait_variant": (("segmented" if segmented else "baseline")
                         + ("+hip-roll-limit" if hip_roll_limit_deg else "")) if gait_mode else None,
        "seg_scale": seg_scale if gait_mode and segmented else None,
        "hip_roll_limit_deg": hip_roll_limit_deg if gait_mode else None,
        "hip_roll_scale": hip_roll_scale if gait_mode else None,
        "hip_roll_bal_scale": hip_roll_bal_scale if gait_mode else None,
        "foot_width_m": foot_width if gait_mode else None,
        "hip_roll_after_s": hip_roll_after if gait_mode else None,
        "sim_seconds": round(seconds, 1),
        "final_pelvis_xyz": [round(float(v), 4) for v in data.qpos[:3]],
        "min_pelvis_z_m": round(min_pelvis_z, 4),
        "max_tilt_deg": round(math.degrees(max_tilt), 2),
        "peak_torque_nm": round(peak_torque, 2),
        "fell_at_s": fell_at,
        "standing": bool(data.qpos[2] > 0.5 and math.degrees(max_tilt) < 25),
    }
    if gait_mode:
        # Success = ends upright with pelvis raised by the climbed height.
        result["hip_roll_max_outward_before_fall"] = hip_out
        result["lead_foot_max_before_fall"] = lead_max
        result["lead_foot_first_step_contact"] = lead_first_contact
        result["weight_shift"] = weight_shift
        result["settle_s"] = settle
        result["capture_lead"] = capture_lead
        result["forward_shift_m"] = forward_shift
        result["com_at_trailing_lift"] = com_at_lift
        result["com_best_lateral_offset_after_lead_plant"] = (
            {'t_s': com_best_lateral[0], 'abs_offset_m': com_best_lateral[1]}
            if com_best_lateral else None)
        result["climbed"] = bool(
            fell_at is None
            and data.qpos[2] > 0.60 + riser * cycles
            and data.qpos[0] > 0.40
            and math.degrees(max_tilt) < 25)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True,
                    help="Directory containing the model XML and meshes/ "
                         "(X2_URDF-v1.4.0 for X2 Ultra-N, from AgibotTech/agibot_x2_urdf)")
    ap.add_argument("--model-file", default="X2-Ultra.xml",
                    help="Model XML filename inside --model-dir")
    ap.add_argument("--riser", type=float, default=0.10)
    ap.add_argument("--tread", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=5.0,
                    help="standing-test duration (gait mode sets its own)")
    ap.add_argument("--gait", action="store_true",
                    help="run the stair-ascent gait instead of standing")
    ap.add_argument("--cycles", type=int, default=1,
                    help="stair cycles to climb in gait mode")
    ap.add_argument("--step-extra", type=float, default=0.0,
                    help="extra forward ankle placement on stair cycles (m), "
                         "e.g. 0.03/0.05/0.08 for a deeper step")
    ap.add_argument("--segmented", action="store_true",
                    help="segmented swing: raise thigh, then shank, then place foot")
    ap.add_argument("--seg-scale", type=float, default=1.0,
                    help="amplitude scale for segmented swing offsets")
    ap.add_argument("--hip-roll-limit-deg", type=float, default=20.0,
                    help="cap outward hip roll / thigh flip (deg); "
                         "default 20, 0 disables (baseline)")
    ap.add_argument("--hip-roll-scale", type=float, default=1.0,
                    help="scale IK hip-roll term, e.g. 0.5")
    ap.add_argument("--hip-roll-bal-scale", type=float, default=1.0,
                    help="scale hip-roll balance-feedback gain, e.g. 0")
    ap.add_argument("--foot-width", type=float, default=None,
                    help="override lateral foot placement (m), e.g. 0.12")
    ap.add_argument("--hip-roll-after", type=float, default=14.8,
                    help="apply hip-roll constraints only from this time (s); "
                         "14.8 = stair cycle only, after approach step")
    ap.add_argument("--weight-shift", type=float, default=1.0,
                    help="scale lateral pelvis shift onto lead foot before "
                         "trailing lift on stair cycles, e.g. 1.5/2.0")
    ap.add_argument("--settle", type=float, default=0.0,
                    help="hold seconds at full weight shift before trailing lift")
    ap.add_argument("--capture-lead", action="store_true",
                    help="capture-point feedback references lead foot once planted")
    ap.add_argument("--forward-shift", type=float, default=0.0,
                    help="extra forward pelvis shift onto lead foot (m)")
    ap.add_argument("--viewer", action="store_true",
                    help="open the interactive MuJoCo viewer (needs a display)")
    ap.add_argument("--video", type=Path, default=None,
                    help="render to a video/gif file, e.g. gait.mp4")
    ap.add_argument("--render", type=Path, default=None,
                    help="alias of --video")
    args = ap.parse_args()
    result = run(Path(args.model_dir), args.riser, args.tread,
                 args.steps, args.seconds, args.video or args.render,
                 args.model_file, gait_mode=args.gait, cycles=args.cycles,
                 viewer=args.viewer, step_extra=args.step_extra,
                 segmented=args.segmented, seg_scale=args.seg_scale,
                 hip_roll_limit_deg=args.hip_roll_limit_deg,
                 hip_roll_scale=args.hip_roll_scale,
                 hip_roll_bal_scale=args.hip_roll_bal_scale,
                 foot_width=args.foot_width,
                 hip_roll_after=args.hip_roll_after,
                 weight_shift=args.weight_shift, settle=args.settle,
                 capture_lead=args.capture_lead,
                 forward_shift=args.forward_shift)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
