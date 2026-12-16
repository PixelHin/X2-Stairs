"""Agibot X2 Ultra-N articulation config for Isaac Lab 2.3.1.

Joint names / effort limits taken from the official v1.4.0 URDF
(X2-Ultra.urdf): 31 revolute joints, total mass ~44.8 kg.
Leg effort limits: hip/knee 120 N.m, ankle pitch 60, ankle roll 36.
ARMS VERSION (Stage B arm-swing, 2026-12-16): policy controls legs +
waist + shoulder pitch/roll (19 DoF) so arms can counter-swing for
balance (Li gait guidance). Elbow/wrist/shoulder-yaw/head stay held
at default pose. Interface changed 15->19 DoF / obs 244->256: old
checkpoints CANNOT resume directly; use
scripts/surgery_expand_arms.py to expand weights first.
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# USD produced by scripts/convert_urdf.py (see README). Override with
# the X2_USD_PATH environment variable if you put it elsewhere.
USD_PATH = os.environ.get(
    "X2_USD_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "assets", "x2_ultra.usd"),
)

# Policy-controlled joints, in a fixed order. Keep this order identical
# in training, ONNX export and deployment.
LEG_WAIST_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
]

# Arms version: + shoulder pitch/roll (19 DoF). List order here does
# NOT set interface order (preserve_order is off); Isaac articulation
# order filtered to these 19 is (verified full order 2026-12-15):
# left_hip_pitch, right_hip_pitch, waist_yaw, left_hip_roll,
# right_hip_roll, waist_pitch, left_hip_yaw, right_hip_yaw,
# waist_roll, left_knee, right_knee, left_shoulder_pitch,
# right_shoulder_pitch, left_ankle_pitch, right_ankle_pitch,
# left_shoulder_roll, right_shoulder_roll, left_ankle_roll,
# right_ankle_roll. Export/replay/surgery use THAT order.
POLICY_JOINTS = LEG_WAIST_JOINTS + [
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
]

# Slight crouch. Sign conventions from the MuJoCo prototype: knee
# flexion is positive, hip pitch negative raises the thigh forward.
# Pelvis height in the MuJoCo standing test was ~0.67 m.
DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.10,
    ".*_hip_roll_joint": 0.0,
    ".*_hip_yaw_joint": 0.0,
    ".*_knee_joint": 0.20,
    ".*_ankle_pitch_joint": -0.10,
    ".*_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "waist_roll_joint": 0.0,
    ".*_shoulder_pitch_joint": 0.20,
    ".*_shoulder_roll_joint": 0.0,
    ".*_shoulder_yaw_joint": 0.0,
    ".*_elbow_joint": -0.30,
    ".*_wrist_.*_joint": 0.0,
    "head_.*_joint": 0.0,
}

X2_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.72),
        joint_pos=DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    actuators={
        # PD gains are starting guesses scaled by effort limit; tune
        # from training logs. They are NOT official AimDK values.
        # v9: policy joints use DelayedPDActuatorCfg (explicit PD like
        # MuJoCo, command delay 0-3 physics steps sampled per env at
        # reset) instead of implicit solver PD, for Sim2Sim robustness.
        # Arms/head stay implicit.
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip_.*_joint", ".*_knee_joint"],
            effort_limit=120.0,
            effort_limit_sim=120.0,
            velocity_limit=11.94,
            velocity_limit_sim=11.94,
            stiffness=200.0,
            damping=5.0,
            min_delay=0,  # v9: 0-3 physics steps = 0-15 ms
            max_delay=3,
        ),
        # Effort/velocity limits below match the URDF per joint group
        # (ankle roll 36, waist pitch/roll 36, wrists 6, head 2-3 N.m).
        "ankle_pitch": DelayedPDActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint"],
            effort_limit=60.0,
            effort_limit_sim=60.0,
            velocity_limit=13.61,
            velocity_limit_sim=13.61,
            stiffness=100.0,
            damping=3.0,
            min_delay=0,  # v9: 0-3 physics steps = 0-15 ms
            max_delay=3,
        ),
        "ankle_roll": DelayedPDActuatorCfg(
            joint_names_expr=[".*_ankle_roll_joint"],
            effort_limit=36.0,
            effort_limit_sim=36.0,
            velocity_limit=14.66,
            velocity_limit_sim=14.66,
            stiffness=80.0,
            damping=2.5,
            min_delay=0,  # v9: 0-3 physics steps = 0-15 ms
            max_delay=3,
        ),
        "waist_yaw": DelayedPDActuatorCfg(
            joint_names_expr=["waist_yaw_joint"],
            effort_limit=120.0,
            effort_limit_sim=120.0,
            velocity_limit=11.94,
            velocity_limit_sim=11.94,
            stiffness=150.0,
            damping=4.0,
            min_delay=0,  # v9: 0-3 physics steps = 0-15 ms
            max_delay=3,
        ),
        "waist_pitch_roll": DelayedPDActuatorCfg(
            joint_names_expr=["waist_pitch_joint", "waist_roll_joint"],
            effort_limit=36.0,
            effort_limit_sim=36.0,
            velocity_limit=14.66,
            velocity_limit_sim=14.66,
            stiffness=100.0,
            damping=3.0,
            min_delay=0,  # v9: 0-3 physics steps = 0-15 ms
            max_delay=3,
        ),
        # Arms version: shoulders are policy joints now, so explicit
        # DelayedPD like legs (same gains as before: 60 / 2.0).
        "arms": DelayedPDActuatorCfg(
            joint_names_expr=[".*_shoulder_pitch_joint",
                              ".*_shoulder_roll_joint"],
            effort_limit=60.0,
            effort_limit_sim=60.0,
            velocity_limit=13.61,
            velocity_limit_sim=13.61,
            stiffness=60.0,
            damping=2.0,
            min_delay=0,
            max_delay=3,
        ),
        "arms_small": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_yaw_joint", ".*_elbow_joint",
                              ".*_wrist_yaw_joint"],
            effort_limit_sim=36.0,
            velocity_limit_sim=14.66,
            stiffness=50.0,
            damping=1.5,
        ),
        "wrists_head": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist_pitch_joint", ".*_wrist_roll_joint",
                              "head_.*_joint"],
            effort_limit_sim=6.0,
            velocity_limit_sim=15.71,
            stiffness=20.0,
            damping=0.8,
        ),
    },
)
