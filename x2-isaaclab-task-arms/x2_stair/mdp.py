"""Custom MDP terms for the X2 stair task (standard terms come from
isaaclab.envs.mdp). Kept small and explicit so failures are easy to
trace on a machine we cannot test on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def stair_progress(env: "ManagerBasedRLEnv",
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward forward + upward progress of the pelvis.

    On flat ground this is ~forward velocity; on stairs the height
    term rewards actually gaining a step instead of shuffling into
    the riser. Uses root velocity in world frame.
    """
    asset = env.scene[asset_cfg.name]
    vel_w = asset.data.root_lin_vel_w
    # Inverted-pyramid stairs rise in every direction away from the
    # centre platform, so reward radial outward velocity (relative to
    # the env origin), not just world +x.
    rel_xy = asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    radial = rel_xy / torch.clamp(
        torch.linalg.norm(rel_xy, dim=1, keepdim=True), min=0.1)
    outward_vel = (vel_w[:, :2] * radial).sum(dim=1)
    return outward_vel + 1.0 * torch.clamp(vel_w[:, 2], min=0.0)  # v10: was 2.0, less reward for vertical lunging


def feet_clearance(env: "ManagerBasedRLEnv",
                   sensor_cfg: SceneEntityCfg,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                   target_height: float = 0.10) -> torch.Tensor:
    """Reward swing-foot height up to target_height (10 cm default,
    enough to clear a 10 cm riser; raise for 13/16 cm stages).

    Feet in contact contribute 0 so the policy is not rewarded for
    standing tall.
    """
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    # Articulation body ids come from asset_cfg; sensor_cfg.body_ids are
    # indices into the contact sensor only and must not index body_pos_w.
    foot_ids = asset_cfg.body_ids
    foot_z = asset.data.body_pos_w[:, foot_ids, 2]
    in_contact = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].abs() > 1.0
    # Measure swing height relative to the lower (stance) foot, not
    # world z: on stairs world foot_z grows with each step climbed,
    # which would saturate this term regardless of actual clearance.
    clearance = torch.clamp(
        foot_z - foot_z.min(dim=1, keepdim=True).values,
        min=0.0, max=target_height)
    clearance = torch.where(in_contact, torch.zeros_like(clearance), clearance)
    return clearance.sum(dim=1)


def feet_contact(env: "ManagerBasedRLEnv",
                 sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Fraction of feet in contact; small positive weight encourages
    keeping support instead of hopping/falling."""
    sensor = env.scene.sensors[sensor_cfg.name]
    in_contact = (sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].abs() > 1.0).float()
    return in_contact.mean(dim=1)


def root_height_below_minimum_relative(
        env: "ManagerBasedRLEnv", minimum_height: float = 0.35,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Terminate if pelvis height above the env origin is too low.

    The stock mdp.root_height_below_minimum uses absolute world z.
    Inverted-pyramid stair terrain sits below z=0 (centre platform at
    the bottom), so absolute height terminated every episode at
    step 1. Relative to env origin works on flat and stairs alike.
    """
    asset = env.scene[asset_cfg.name]
    rel_z = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return rel_z < minimum_height


def height_gain(env: "ManagerBasedRLEnv",
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward pelvis height above env origin (clamped).

    v7 policy survived but gained 0.000 m: velocity tracking alone
    was satisfiable on the centre platform. Paying for absolute
    height above spawn makes staying on the platform worth ~0 and
    each riser climbed worth riser_height * weight per step.
    Clamp at 1.0 m so jumping/falling off top cannot farm reward.
    """
    asset = env.scene[asset_cfg.name]
    rel_z = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    # subtract nominal pelvis height ~0.72 so flat/platform ~0
    return torch.clamp(rel_z - 0.72, min=0.0, max=1.0)


def low_outward_progress(env: "ManagerBasedRLEnv",
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalty term (negative weight): 1 when outward+up velocity
    is near zero, 0 when making progress. Discourages standing /
    circling on the platform instead of climbing."""
    asset = env.scene[asset_cfg.name]
    vel_w = asset.data.root_lin_vel_w
    rel_xy = asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    radial = rel_xy / torch.clamp(
        torch.linalg.norm(rel_xy, dim=1, keepdim=True), min=0.1)
    outward_vel = (vel_w[:, :2] * radial).sum(dim=1)
    progress = outward_vel + torch.clamp(vel_w[:, 2], min=0.0)
    return torch.clamp(0.2 - progress, min=0.0, max=0.2) / 0.2


def _feet_in_contact(env, sensor_cfg):
    sensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].abs() > 1.0


def single_support(env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """v10 alternating-gait reward: 1 when exactly one foot is in
    contact (single support, the other foot swinging), 0 otherwise.
    Lunging with both feet / body does not earn this."""
    in_contact = _feet_in_contact(env, sensor_cfg)
    return (in_contact.sum(dim=1) == 1).float()


def both_feet_airborne(env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """v10 penalty term (negative weight): 1 when neither foot is in
    contact. Jumping/lunging onto the next step is penalised;
    walking keeps at least one foot down."""
    in_contact = _feet_in_contact(env, sensor_cfg)
    return (~in_contact.any(dim=1)).float()


def pelvis_drop(
        env: "ManagerBasedRLEnv", target_height: float = 0.66,
        floor: float = 0.50,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalty term (negative weight): 0 at or above target_height, 1 at floor.

    v3 died with the pelvis at ~0.51 m (base_height termination 0.98).
    The exp height kernel is already ~0 that far below 0.70 m, so it
    has no gradient in the collapse. This ramp stays steep from a
    normal walking pelvis (MuJoCo stand ~0.66 m) down to the 0.50 m
    termination floor.
    """
    asset = env.scene[asset_cfg.name]
    rel_z = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    span = max(target_height - floor, 1e-3)
    return torch.clamp((target_height - rel_z) / span, min=0.0, max=1.0)

def stance_knee_bend(
        env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg,
        limit: float = 0.60,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalty term (negative weight): stance-knee flexion past `limit`.

    Knee flexion is positive; the nominal pose is 0.20 rad. A walking
    bend under `limit` is free. Extra flexion on a foot that is in
    contact drops the pelvis, which is how v3 collapsed. The swing
    knee is ignored so the swing leg can fold.
    """
    asset = env.scene[asset_cfg.name]
    in_contact = _feet_in_contact(env, sensor_cfg).float()
    knee_l = asset.data.joint_pos[:, _joint_index(asset, "left_knee_joint")]
    knee_r = asset.data.joint_pos[:, _joint_index(asset, "right_knee_joint")]
    excess_l = torch.clamp(knee_l - limit, min=0.0, max=1.0)
    excess_r = torch.clamp(knee_r - limit, min=0.0, max=1.0)
    weighted = excess_l * in_contact[:, 0] + excess_r * in_contact[:, 1]
    denom = torch.clamp(in_contact.sum(dim=1), min=1.0)
    return weighted / denom

def base_height_maintenance(
        env: "ManagerBasedRLEnv", target_height: float = 0.70,
        std: float = 0.06,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """v11 Stage A: exp reward for pelvis height near nominal.

    Height is relative to the env origin (flat terrain: origin z=0).
    Nominal spawn is 0.72 m and the MuJoCo standing pelvis was
    ~0.67 m, so target 0.70 m with a soft 6 cm kernel rewards a
    natural crouch without forcing a rigid exact height.
    """
    asset = env.scene[asset_cfg.name]
    rel_z = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.exp(-((rel_z - target_height) / std) ** 2)


def pelvis_height_floor_l2(
        env: "ManagerBasedRLEnv", floor_height: float = 0.62,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Stage B v4: quadratic penalty only below a pelvis-height floor.

    v3 mid-training (iter 3582) fixed tilting (bad_orientation
    0.7046 -> 0.0126) but episodes then ended upright by sinking:
    base_height termination 0.9912 at the 0.50 m minimum. The
    Gaussian base_height_maintenance (target 0.70, std 0.06) is
    ~0.002 at z=0.55, so its gradient vanishes exactly when the
    policy needs to recover height. This term is 0 at normal
    walking height (~0.66 m) and grows quadratically below
    0.62 m, giving a recovery gradient all the way to termination
    without fighting the natural crouch. Pair with negative weight.
    """
    asset = env.scene[asset_cfg.name]
    rel_z = asset.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.clamp(floor_height - rel_z, min=0.0) ** 2


def base_xy_drift_l2(
        env: "ManagerBasedRLEnv",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """v11 Stage A penalty term: squared horizontal drift from the
    env origin (spawn area). Capped so a fallen/slid robot does not
    produce an unbounded penalty that swamps every other term."""
    asset = env.scene[asset_cfg.name]
    rel_xy = asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    return torch.clamp((rel_xy ** 2).sum(dim=1), max=1.0)


def joint_velocity_l2(
        env: "ManagerBasedRLEnv",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """v11 Stage A penalty term: sum of squared joint velocities
    over the policy joints in asset_cfg (all joints if unspecified).
    Standing should be quiet, not jittering in place."""
    asset = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return (joint_vel ** 2).sum(dim=1)


def horizontal_velocity_l2(
        env: "ManagerBasedRLEnv",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """v11 Stage A penalty term: squared horizontal pelvis speed.
    Complements velocity tracking at near-zero commands, where the
    exponential tracking kernel is too forgiving of slow drift."""
    asset = env.scene[asset_cfg.name]
    vel_xy = asset.data.root_lin_vel_w[:, :2]
    return (vel_xy ** 2).sum(dim=1)


def forward_progress_clamped(
        env: "ManagerBasedRLEnv", command_name: str = "base_velocity",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Stage B v2: pay for actual forward speed, capped at command.

    v1 paid alive + exponential tracking; standing still earned
    alive 0.9584/episode while tracking a 0.3-0.6 m/s command from
    standstill still earned a partial kernel value, so the policy
    stood still (0.01 m in 20 s, vel error == command). This term
    is 0 at standstill and rises linearly with body-frame forward
    velocity up to the commanded speed; overspeed earns no extra,
    so sprinting/lunging cannot farm it (v10 lesson). Zero when
    the command is ~0 (standing envs).
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_x = cmd[:, 0]
    # arms-v3: pay velocity projected onto the commanded direction
    # (body-frame command vector), not body-x alone, so sideways
    # motion cannot masquerade as forward progress. Cap at the
    # commanded speed magnitude.
    cmd_xy = cmd[:, :2]
    cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
    cmd_dir = cmd_xy / torch.clamp(cmd_speed.unsqueeze(1), min=1e-3)
    vel_along = (asset.data.root_lin_vel_b[:, :2] * cmd_dir).sum(dim=1)
    active = (cmd_x > 0.05).float()
    return active * torch.minimum(
        torch.clamp(vel_along, min=0.0), cmd_speed)


def stillness_under_command(
        env: "ManagerBasedRLEnv", command_name: str = "base_velocity",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Stage B v2 penalty term (negative weight): ~1 when a nonzero
    forward command is given but body-frame forward speed is near
    zero, fading to 0 at half the commanded speed. Standing envs
    (command ~0) are exempt. Directly taxes the v1 failure mode:
    collecting alive reward while ignoring the command."""
    asset = env.scene[asset_cfg.name]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    vel_x_b = asset.data.root_lin_vel_b[:, 0]
    active = (cmd_x > 0.05).float()
    ratio = vel_x_b / torch.clamp(0.5 * cmd_x, min=0.025)
    return active * torch.clamp(1.0 - ratio, min=0.0, max=1.0)


# --- v11 Stage B v3: waist counter-swing gait terms (2026-12-15) ---
# Li's gait guidance: raise front left foot + right arm, keep upper
# body balanced, shift COM onto front foot, bring rear foot forward,
# then right foot + left arm. Arms stay LOCKED (15 DoF interface,
# checkpoint resume compatible; Li chose not to expand arm joints),
# so the arm counter-swing is approximated by waist counter-rotation
# and the COM shift is rewarded directly during single support.

_JOINT_INDEX_CACHE = {}


def _joint_index(asset, name):
    """Index of a joint in articulation order, cached per asset.

    joint_pos columns follow articulation order (preserve_order is
    NOT set anywhere); looking joints up by name avoids hard-coding
    positions that would silently break if the USD order changes.
    """
    key = (id(asset), name)
    if key not in _JOINT_INDEX_CACHE:
        _JOINT_INDEX_CACHE[key] = asset.joint_names.index(name)
    return _JOINT_INDEX_CACHE[key]


def _body_index(asset, name):
    key = (id(asset), "body:" + name)
    if key not in _JOINT_INDEX_CACHE:
        _JOINT_INDEX_CACHE[key] = asset.body_names.index(name)
    return _JOINT_INDEX_CACHE[key]


def waist_counter_rotation(
        env: "ManagerBasedRLEnv", command_name: str = "base_velocity",
        cap: float = 0.05,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward waist_yaw anti-phase with the hip-pitch split.

    Human walking: left leg forward <=> right arm forward, torso
    counter-rotates against the pelvis. With arms locked, waist_yaw
    is the available counter-swing joint. Term pays for
        -waist_yaw * (left_hip_pitch - right_hip_pitch) > 0
    i.e. waist twisted opposite to the leg split, clamped at `cap`
    (rad^2) and normalised to [0, 1]. Standing with legs together
    has hip split ~0, so a static twisted pose earns ~nothing;
    gated to nonzero forward command so standing envs cannot farm
    it by splitting the legs. SIGN ASSUMPTION: hip_pitch forward
    swing and waist_yaw share the URDF axis convention such that
    anti-phase gives a negative product. If MuJoCo video shows the
    waist twisting WITH the front leg instead of against it, flip
    the sign here (weight is small on purpose).
    """
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos
    waist_yaw = joint_pos[:, _joint_index(asset, "waist_yaw_joint")]
    hip_l = joint_pos[:, _joint_index(asset, "left_hip_pitch_joint")]
    hip_r = joint_pos[:, _joint_index(asset, "right_hip_pitch_joint")]
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    active = (cmd_x > 0.05).float()
    return active * torch.clamp(
        -waist_yaw * (hip_l - hip_r), min=0.0, max=cap) / cap


def _quat_rotate_inverse(quat_wxyz, vec_w):
    """Rotate world vectors into body frame. quat is (w, x, y, z),
    Isaac Lab root_quat_w convention."""
    w = quat_wxyz[:, 0:1]
    xyz = quat_wxyz[:, 1:4]
    # v_b = v_w - 2w (q_xyz x v_w) + 2 q_xyz x (q_xyz x v_w)
    # (inverse rotation, q conjugated)
    cross1 = torch.cross(xyz, vec_w, dim=1)
    cross2 = torch.cross(xyz, cross1, dim=1)
    return vec_w - 2.0 * w * cross1 + 2.0 * cross2


def com_over_stance_foot(
        env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg,
        command_name: str = "base_velocity", std: float = 0.10,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward lateral COM shift onto the stance foot.

    Li's guidance: shift weight onto the front/support foot before
    lifting the rear foot. During single support (exactly one foot
    in contact, nonzero forward command), pay exp(-(y/std)^2) where
    y is the stance foot's lateral offset from the pelvis in body
    frame: pelvis centred between the feet gives |y| ~ half hip
    width (low pay), pelvis shifted over the stance foot gives
    y ~ 0 (full pay). Pelvis xy is used as the COM proxy (arms
    locked, torso upright reward keeps the true COM near pelvis xy).
    Longitudinal offset is NOT rewarded: in walking the COM passes
    over the foot, forcing it to stay would fight forward progress.
    Sensor columns are assumed [left, right], same assumption as
    feet_clearance; foot body positions are looked up by name.
    """
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    in_contact = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].abs() > 1.0
    single = (in_contact.sum(dim=1) == 1)
    left_stance = in_contact[:, 0] & single
    foot_l = asset.data.body_pos_w[:, _body_index(asset, "left_ankle_roll_link")]
    foot_r = asset.data.body_pos_w[:, _body_index(asset, "right_ankle_roll_link")]
    stance_foot = torch.where(left_stance.unsqueeze(1), foot_l, foot_r)
    rel_w = stance_foot - asset.data.root_pos_w
    rel_b = _quat_rotate_inverse(asset.data.root_quat_w, rel_w)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    active = ((cmd_x > 0.05) & single).float()
    return active * torch.exp(-((rel_b[:, 1] / std) ** 2))


def torso_tilt_l2(
        env: "ManagerBasedRLEnv",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalty term (negative weight): squared tilt of the pelvis
    from upright, via projected gravity xy (= sin^2 of tilt angle).
    v2 MuJoCo video: torso leaning/swaying then falling,
    bad_orientation termination 0.8033. Complements
    flat_orientation_l2 with an explicitly tilt-shaped term that
    grows quadratically as the lean increases."""
    asset = env.scene[asset_cfg.name]
    grav_xy = asset.data.projected_gravity_b[:, :2]
    return (grav_xy ** 2).sum(dim=1)


def double_support_shuffle(
        env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg,
        command_name: str = "base_velocity") -> torch.Tensor:
    """Penalty term (negative weight, small): both feet in contact
    while a forward command is active. Real walking passes through
    double support briefly, so the weight must stay small; the term
    taxes shuffling with both feet planted (feet_clearance ~0 in
    v2) and complements single_support / feet_air_time."""
    in_contact = _feet_in_contact(env, sensor_cfg)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    active = (cmd_x > 0.05).float()
    return active * (in_contact.sum(dim=1) == 2).float()


# --- Stage B arms: shoulder counter-swing (2026-12-16) ---
# Li gait guidance: left foot forward + right arm forward, then
# right foot + left arm, upper body balanced throughout.

def arm_counter_swing(
        env: "ManagerBasedRLEnv", command_name: str = "base_velocity",
        cap: float = 0.05,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward shoulder-pitch swing anti-phase to the opposite leg.

    Deviations from default pose: hip_pitch default -0.10 with
    negative = thigh forward (robot_cfg sign convention), so leg
    forward amount = -(hip_pitch + 0.10). Shoulder pitch default
    0.20; SIGN ASSUMPTION: negative deviation = arm forward, same
    convention as hip. Pay clamp(arm_fwd_L*leg_fwd_R +
    arm_fwd_R*leg_fwd_L, 0, cap)/cap in [0,1], gated to nonzero
    forward command. If MuJoCo video shows arms swinging WITH the
    same-side leg (or backward), flip the arm sign here; weight is
    small on purpose.
    """
    asset = env.scene[asset_cfg.name]
    jp = asset.data.joint_pos
    leg_fwd_l = -(jp[:, _joint_index(asset, "left_hip_pitch_joint")] + 0.10)
    leg_fwd_r = -(jp[:, _joint_index(asset, "right_hip_pitch_joint")] + 0.10)
    arm_fwd_l = -(jp[:, _joint_index(asset, "left_shoulder_pitch_joint")] - 0.20)
    arm_fwd_r = -(jp[:, _joint_index(asset, "right_shoulder_pitch_joint")] - 0.20)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    active = (cmd_x > 0.05).float()
    return active * torch.clamp(
        arm_fwd_l * leg_fwd_r + arm_fwd_r * leg_fwd_l,
        min=0.0, max=cap) / cap


def arm_deviation_l2(
        env: "ManagerBasedRLEnv",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalty term (negative weight): squared shoulder deviation
    from default (pitch 0.20, roll 0). Arms should swing modestly
    for balance, not windmill; a 0.3 rad swing costs 0.09 per arm
    before weight, well under the counter-swing pay."""
    asset = env.scene[asset_cfg.name]
    jp = asset.data.joint_pos
    dev = torch.stack([
        jp[:, _joint_index(asset, "left_shoulder_pitch_joint")] - 0.20,
        jp[:, _joint_index(asset, "right_shoulder_pitch_joint")] - 0.20,
        jp[:, _joint_index(asset, "left_shoulder_roll_joint")],
        jp[:, _joint_index(asset, "right_shoulder_roll_joint")],
    ], dim=1)
    return (dev ** 2).sum(dim=1)


# --- Stage B arms-v3: swing knee + heading (2026-12-16) ---
# Li video feedback on v4 model_6148: shuffling small steps, knees
# stiff when stepping, walks right and circles instead of forward.
# Eval: cmd 0.3 ep134 survival 0 forward 0.57 m lateral drift
# mean 0.38 m max tilt 33.9 deg; cmd 0.5 ep81 forward 0.55 m.

def swing_knee_flexion(
        env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg,
        command_name: str = "base_velocity",
        low: float = 0.20, target_low: float = 0.60,
        target_high: float = 0.90, high: float = 1.30,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward swing-knee flexion into the 0.6-0.9 rad band.

    Per swing foot (not in contact, nonzero forward command):
    score 0 at/below nominal knee 0.20 rad (straight-knee shuffle),
    rises linearly to 1 at 0.60, flat 0.60-0.90, falls to 0 at
    1.30 (over-folding earns nothing). Averaged over swing feet;
    0 when no foot is swinging, so standing/double support cannot
    farm it. Stance knee is NOT rewarded here (stance_knee_bend
    separately taxes stance flexion past 0.60). Knee flexion is
    positive (nominal pose 0.20); joints looked up by name, sensor
    columns assumed [left, right] as in feet_clearance.
    """
    asset = env.scene[asset_cfg.name]
    in_contact = _feet_in_contact(env, sensor_cfg)
    swing = (~in_contact).float()
    knee = torch.stack([
        asset.data.joint_pos[:, _joint_index(asset, "left_knee_joint")],
        asset.data.joint_pos[:, _joint_index(asset, "right_knee_joint")],
    ], dim=1)
    rise = torch.clamp((knee - low) / max(target_low - low, 1e-3),
                       min=0.0, max=1.0)
    fall = torch.clamp((high - knee) / max(high - target_high, 1e-3),
                       min=0.0, max=1.0)
    score = torch.minimum(rise, fall)
    cmd_x = env.command_manager.get_command(command_name)[:, 0]
    active = (cmd_x > 0.05).float()
    denom = torch.clamp(swing.sum(dim=1), min=1.0)
    return active * (score * swing).sum(dim=1) / denom


def lateral_velocity_error_l2(
        env: "ManagerBasedRLEnv", command_name: str = "base_velocity",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalty term (negative weight): squared lateral velocity
    error (body-frame vy minus commanded vy), clamped at 0.25.
    v4 eval lateral drift mean 0.38 m while forward was 0.57 m:
    the robot walked sideways/right. track_lin_vel_xy_exp is a
    joint xy kernel and can stay partially paid while drifting;
    this taxes the lateral component specifically. With commanded
    vy ~0 it is simply |vy|^2."""
    asset = env.scene[asset_cfg.name]
    cmd_y = env.command_manager.get_command(command_name)[:, 1]
    err = asset.data.root_lin_vel_b[:, 1] - cmd_y
    return torch.clamp(err ** 2, max=0.25)


def yaw_rate_error_l2(
        env: "ManagerBasedRLEnv", command_name: str = "base_velocity",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalty term (negative weight): squared yaw-rate error
    (body-frame wz minus commanded wz), clamped at 0.25. The
    circling in Li's MuJoCo video is untracked yaw: commands ask
    for ~0 yaw rate while the robot keeps turning right. The
    exponential track_ang_vel_z kernel saturates far from target;
    this quadratic keeps a gradient. Pair with stronger
    track_ang_vel_z weight / tighter std in X2WalkEnvCfg."""
    asset = env.scene[asset_cfg.name]
    cmd_wz = env.command_manager.get_command(command_name)[:, 2]
    err = asset.data.root_ang_vel_b[:, 2] - cmd_wz
    return torch.clamp(err ** 2, max=0.25)
