"""Manager-based velocity / stair env configs for X2 Ultra-N.

Two configs share everything except terrain and command ranges:
  X2FlatEnvCfg   - milestone 1: stand / walk on flat ground.
  X2StairsEnvCfg - milestone 2: INVERTED pyramid stairs (platform at
                   the bottom, steps rise outward, so walking away from
                   spawn is ASCENT; plain pyramid stairs would train
                   descent from a raised centre platform), tread (step_width)
                   0.25 m, riser curriculum via terrain levels
                   (step_height_range 0.05 -> 0.16 m; rows interpolate
                   difficulty, so early rows ~5-10 cm, later 13-16 cm).

v8: height scan obs (244 dim) + anti-avoidance rewards.
v9: domain randomization for Sim2Sim robustness (v8 policy fell in
MuJoCo replay in ~1.7 s despite height_gain 0.0208 in Isaac).
v10: gait-quality rewards. Li observed the robot lunging/falling
onto stairs instead of walking up: height_gain paid for height
however achieved. v10 keeps v9 DR, penalises torso/knee/shin/thigh
contact, rewards alternating single support + feet air time,
penalises both-feet-airborne and vertical-velocity spikes, and
halves height_gain weight so lunging is no longer dominant.
Obs 244 / action 15 interface UNCHANGED: v8 checkpoints can resume.
Ascent only is the project scope, hence the inverted terrain:
every direction away from the centre platform goes up.

v11 Stage A (X2StandEnvCfg, --task stand): flat standing FIRST.
v10 learned to lunge up stairs in Isaac (height gained, survival
0-3%) but could not stand in MuJoCo (~1.3 s). Stage A removes all
stair/height/progress rewards, pays alive + upright + nominal
height + feet contact, penalises falling, drift, joint velocity
and action jitter, uses >=50% standing commands and extremely
narrow DR. Do NOT resume v10 stair checkpoints for Stage A; start
from the v8 flat checkpoint or scratch. Gate: Isaac survival
>=95% and MuJoCo standing >10 s before Stage B (flat walking).
Stage A PASSED 2026-12-15 (model_250.pt, run 2026-12-15_09-51-57:
Isaac survival 1.00, MuJoCo standing >19 s after joint-order fix).

ARMS VERSION: 19 DoF / obs 256, resume ONLY a surgery-expanded
checkpoint (scripts/surgery_expand_arms.py).
v11 Stage B (X2WalkEnvCfg, --task walk): flat walking, resume the
Stage A checkpoint. Forward commands 0.2-0.6 m/s, standing 20%,
tracking rewards main, alive + termination penalty retained,
medium DR, DelayedPD 0-2 steps. Stair/height rewards stay OFF.
Gate: Isaac survival >=90% and episode >=900/1000, MuJoCo flat
walking >10 s at pd-scale 0.8/1.0/1.2, before Stage C (single
step). JOINT ORDER: preserve_order is deliberately NOT set (see
X2WalkEnvCfg docstring); changing it invalidates checkpoint resume.
"""

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab.envs.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import terrain_levels_vel
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vel_mdp  # v10: feet_air_time

from . import mdp as x2_mdp
from .robot_cfg import LEG_WAIST_JOINTS, POLICY_JOINTS, X2_CFG

FEET_BODIES = ["left_ankle_roll_link", "right_ankle_roll_link"]


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot = X2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
        history_length=3,
        track_air_time=True,
    )
    body_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(pelvis|torso_link)",
        history_length=3,
        track_air_time=False,
    )
    # v10: leg/trunk contact sensor for undesired_contacts penalty.
    # Body names from official v1.4.0 URDF link list: thigh =
    # *_hip_pitch_link, shin = *_knee_link, plus ankle pitch, waist,
    # pelvis, torso. Feet (*_ankle_roll_link) deliberately excluded.
    # Separate from body_contact so knee/shin contact is penalised
    # but does not terminate the episode (only pelvis/torso does).
    leg_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(pelvis|torso_link|waist_.*_link|.*_hip_.*_link|.*_knee_link|.*_ankle_pitch_link)",
        history_length=3,
        track_air_time=False,
    )
    # v8: height scan so policy can SEE stairs (v7 was blind and
    # learned to stay on centre platform, height gained 0.000).
    # Grid 1.6x1.0 m at 0.1 m resolution = 17x11 = 187 rays,
    # yaw-aligned to pelvis, cast onto terrain mesh.
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )


@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.2,
        rel_heading_envs=0.0,
        heading_command=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.6),
            lin_vel_y=(-0.2, 0.2),
            ang_vel_z=(-0.4, 0.4),
            heading=None,
        ),
    )


@configclass
class ActionsCfg:
    # preserve_order deliberately NOT set: articulation order is the
    # trained interface. Changing it invalidates checkpoint resume.
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=POLICY_JOINTS,
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel,
            noise=Unoise(n_min=-0.05, n_max=0.05))
        base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.05, n_max=0.05))
        projected_gravity = ObservationTermCfg(func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.02, n_max=0.02))
        velocity_commands = ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=POLICY_JOINTS)})
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-0.1, n_max=0.1),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=POLICY_JOINTS)})
        actions = ObservationTermCfg(func=mdp.last_action)
        # v8: 187 height-scan values. mdp.height_scan returns
        # sensor_z - hit_z - offset(0.5); clip (-1,1), noise +-0.1.
        # Deployment must reproduce grid order, offset and clip.
        height_scan = ObservationTermCfg(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0))

        def __post_init__(self):
            self.enable_corruption = True  # v9: obs noise on (incl. height scan)
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_base = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-0.4, 0.4)},
            "velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2),
                               "z": (-0.1, 0.1), "roll": (-0.15, 0.15),
                               "pitch": (-0.15, 0.15), "yaw": (-0.2, 0.2)},
        },
    )
    reset_robot_joints = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.85, 1.15), "velocity_range": (-0.2, 0.2)},
    )
    # Domain randomization (basics; widen after flat walking works).
    physics_material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.4),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
        },
    )
    base_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "mass_distribution_params": (-3.0, 5.0),
            "operation": "add",
        },
    )
    # --- v9 domain randomization (Sim2Sim robustness) ---
    # PD gains: MuJoCo explicit PD felt much softer than Isaac implicit
    # at the same nominal gains; train across a wide gain range.
    actuator_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.7, 1.4),
            "damping_distribution_params": (0.5, 2.0),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    # Link masses (all bodies) +-10%; pelvis gets the add term above too.
    link_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    # Pelvis centre-of-mass offset.
    base_com = EventTermCfg(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05),
                          "z": (-0.02, 0.02)},
        },
    )
    # Joint armature + friction: MuJoCo model has armature 0.03 and
    # frictionloss 0.3 that the URDF training model lacks. "add" from
    # the USD defaults covers that gap. Separate terms so either can
    # be disabled if PhysX complains (see README).
    joint_armature = EventTermCfg(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": (0.0, 0.05),
            "operation": "add",
        },
    )
    joint_friction = EventTermCfg(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.0, 0.3),
            "operation": "add",
        },
    )
    push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class RewardsCfg:
    track_lin_vel_xy = RewardTermCfg(
        func=mdp.track_lin_vel_xy_exp, weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5})
    track_ang_vel_z = RewardTermCfg(
        func=mdp.track_ang_vel_z_exp, weight=0.5,
        params={"command_name": "base_velocity", "std": 0.5})
    lin_vel_z = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-4.0)  # v10: was -2.0, penalise vertical lunging
    ang_vel_xy = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.15)  # v10: was -0.05, upright torso
    flat_orientation = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-2.5)  # v10: was -1.0
    dof_torques = RewardTermCfg(func=mdp.joint_torques_l2, weight=-1e-5)
    dof_acc = RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7)  # v10: was -1e-7
    action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05)  # v10: was -0.01, smoother actions
    dof_pos_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0)
    # v10: was pelvis/torso only at weight -1.0. Now any thigh /
    # knee(shin) / ankle-pitch / waist / pelvis / torso contact is
    # penalised at -2.0 per body: climbing must be feet-only.
    undesired_contacts = RewardTermCfg(
        func=mdp.undesired_contacts, weight=-2.0,
        params={"threshold": 1.0,
                "sensor_cfg": SceneEntityCfg(
                    "leg_contact", body_names=".*")})
    feet_clearance = RewardTermCfg(
        func=x2_mdp.feet_clearance, weight=1.0,  # v10: was 0.5
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES),
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_BODIES),
                "target_height": 0.10})
    feet_contact = RewardTermCfg(
        func=x2_mdp.feet_contact, weight=0.1,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES)})
    # --- v10 alternating-gait terms ---
    feet_air_time = RewardTermCfg(
        func=vel_mdp.feet_air_time, weight=1.0,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES),
                "command_name": "base_velocity",
                "threshold": 0.3})
    single_support = RewardTermCfg(
        func=x2_mdp.single_support, weight=0.3,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES)})
    both_airborne = RewardTermCfg(
        func=x2_mdp.both_feet_airborne, weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES)})
    # --- v11 Stage A terms (weight 0 except in X2StandEnvCfg) ---
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.0)
    termination_penalty = RewardTermCfg(
        func=mdp.is_terminated, weight=0.0)
    base_height_maintenance = RewardTermCfg(
        func=x2_mdp.base_height_maintenance, weight=0.0,
        params={"target_height": 0.70, "std": 0.06})
    base_drift = RewardTermCfg(
        func=x2_mdp.base_xy_drift_l2, weight=0.0)
    joint_vel = RewardTermCfg(
        func=x2_mdp.joint_velocity_l2, weight=0.0,
        params={"asset_cfg": SceneEntityCfg(
            "robot", joint_names=POLICY_JOINTS)})
    horizontal_vel = RewardTermCfg(
        func=x2_mdp.horizontal_velocity_l2, weight=0.0)
    # Zero on flat (height term ~0), active value comes from stairs cfg.
    stair_progress = RewardTermCfg(func=x2_mdp.stair_progress, weight=0.0)
    # v8 anti-avoidance (weights set in stairs cfg, 0 on flat):
    height_gain = RewardTermCfg(func=x2_mdp.height_gain, weight=0.0)
    low_progress = RewardTermCfg(func=x2_mdp.low_outward_progress, weight=0.0)
    # --- v11 Stage B v2 terms (weight 0 except in X2WalkEnvCfg) ---
    forward_progress = RewardTermCfg(
        func=x2_mdp.forward_progress_clamped, weight=0.0,
        params={"command_name": "base_velocity"})
    stillness = RewardTermCfg(
        func=x2_mdp.stillness_under_command, weight=0.0,
        params={"command_name": "base_velocity"})
    # --- v11 Stage B v3 terms (weight 0 except in X2WalkEnvCfg) ---
    # Li gait guidance, arms locked: waist counter-swing instead of
    # arm swing, COM shift onto stance foot, torso upright.
    waist_counter = RewardTermCfg(
        func=x2_mdp.waist_counter_rotation, weight=0.0,
        params={"command_name": "base_velocity", "cap": 0.05})
    com_stance = RewardTermCfg(
        func=x2_mdp.com_over_stance_foot, weight=0.0,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES),
                "command_name": "base_velocity", "std": 0.10})
    torso_tilt = RewardTermCfg(
        func=x2_mdp.torso_tilt_l2, weight=0.0)
    double_support = RewardTermCfg(
        func=x2_mdp.double_support_shuffle, weight=0.0,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES),
                "command_name": "base_velocity"})
    # --- v11 Stage B v4 term (weight 0 except in X2WalkEnvCfg) ---
    height_floor = RewardTermCfg(
        func=x2_mdp.pelvis_height_floor_l2, weight=0.0,
        params={"floor_height": 0.62})
    # --- Li running v4 terms merged 2026-12-16 (weight 0 except walk) ---
    pelvis_drop = RewardTermCfg(
        func=x2_mdp.pelvis_drop, weight=0.0,
        params={"target_height": 0.66, "floor": 0.50})
    stance_knee = RewardTermCfg(
        func=x2_mdp.stance_knee_bend, weight=0.0,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES),
                "limit": 0.60})
    # --- Stage B arms terms (weight 0 except in X2WalkEnvCfg) ---
    arm_counter = RewardTermCfg(
        func=x2_mdp.arm_counter_swing, weight=0.0,
        params={"command_name": "base_velocity", "cap": 0.05})
    arm_deviation = RewardTermCfg(
        func=x2_mdp.arm_deviation_l2, weight=0.0)
    # --- Stage B arms-v3 terms (weight 0 except in X2WalkEnvCfg) ---
    swing_knee = RewardTermCfg(
        func=x2_mdp.swing_knee_flexion, weight=0.0,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES),
                "command_name": "base_velocity",
                "low": 0.20, "target_low": 0.60,
                "target_high": 0.90, "high": 1.30})
    lateral_vel = RewardTermCfg(
        func=x2_mdp.lateral_velocity_error_l2, weight=0.0,
        params={"command_name": "base_velocity"})
    yaw_rate_error = RewardTermCfg(
        func=x2_mdp.yaw_rate_error_l2, weight=0.0,
        params={"command_name": "base_velocity"})


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    base_contact = TerminationTermCfg(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("body_contact", body_names=".*"),
                "threshold": 1.0})
    base_height = TerminationTermCfg(
        func=x2_mdp.root_height_below_minimum_relative,
        params={"minimum_height": 0.35})
    # v11 Stage A only: tilt termination (None = disabled elsewhere).
    bad_orientation = None


@configclass
class CurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=terrain_levels_vel)


@configclass
class X2FlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=1024, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        # Flat: no terrain curriculum.
        self.curriculum.terrain_levels = None
        self.scene.terrain.terrain_generator = None
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt


STAIRS_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=1.0,
            step_height_range=(0.05, 0.16),
            step_width=0.25,
            platform_width=1.0,  # v8: was 2.0, first step ~0.5 m from centre
            border_width=1.0,
            holes=False,
        ),
    },
)


@configclass
class X2StairsEnvCfg(X2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.env_spacing = 2.5
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = STAIRS_TERRAIN_CFG
        self.scene.terrain.max_init_terrain_level = 2
        # Mostly forward commands on stairs; small lateral/yaw.
        self.commands.base_velocity.ranges.lin_vel_x = (0.1, 0.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.1, 0.1)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.2, 0.2)
        self.commands.base_velocity.rel_standing_envs = 0.05
        # Reward actually gaining height / moving up the stairs.
        self.rewards.stair_progress.weight = 3.0
        self.rewards.height_gain.weight = 2.5  # v10: was 5.0, lunging no longer dominant
        self.rewards.low_progress.weight = -0.5
        self.rewards.feet_clearance.params["target_height"] = 0.20  # v10: was 0.16, clear stair edge
        # Terrain-level curriculum back on.
        self.curriculum.terrain_levels = CurriculumTermCfg(
            func=terrain_levels_vel)


@configclass
class X2StandEnvCfg(X2FlatEnvCfg):
    """v11 Stage A: flat standing. See module docstring / README.

    Same scene, sensors, obs (244) and actions (15) as flat/stairs;
    only commands, rewards, terminations, DR ranges, obs noise and
    actuator delay are tightened. Keeping the interface identical
    means the v8 flat checkpoint can resume and Stage B can later
    resume the Stage A checkpoint without export changes.
    """

    def __post_init__(self):
        super().__post_init__()

        # --- Commands: mostly standing, rest very low speed. ---
        cmd = self.commands.base_velocity
        cmd.rel_standing_envs = 0.6  # >=50% zero-command envs
        cmd.ranges.lin_vel_x = (-0.1, 0.1)
        cmd.ranges.lin_vel_y = (-0.05, 0.05)
        cmd.ranges.ang_vel_z = (-0.1, 0.1)
        cmd.resampling_time_range = (5.0, 10.0)

        # --- Rewards: alive/upright/quiet, NO progress/height. ---
        r = self.rewards
        r.alive.weight = 0.5  # arms-v5: alive paid standing
        r.termination_penalty.weight = -5.0
        r.base_height_maintenance.weight = 1.0
        r.base_drift.weight = -1.0
        r.joint_vel.weight = -0.001
        r.horizontal_vel.weight = -1.0
        # Tighter velocity tracking around near-zero commands.
        r.track_lin_vel_xy.weight = 1.5
        r.track_lin_vel_xy.params["std"] = 0.25
        r.track_ang_vel_z.weight = 0.75
        r.track_ang_vel_z.params["std"] = 0.25
        # Upright and quiet (flat_orientation -2.5 / ang_vel_xy
        # -0.15 / action_rate -0.05 / dof_acc -2.5e-7 inherited).
        r.lin_vel_z.weight = -2.0
        r.dof_torques.weight = -2e-5
        r.undesired_contacts.weight = -2.0  # leg/trunk contact
        r.feet_contact.weight = 0.5  # both feet down
        r.both_airborne.weight = -2.0  # no hopping
        # Explicitly OFF: anything that paid for lunging/stepping.
        r.feet_clearance.weight = 0.0
        r.feet_air_time.weight = 0.0
        r.single_support.weight = 0.0
        r.stair_progress.weight = 0.0
        r.height_gain.weight = 0.0
        r.low_progress.weight = 0.0

        # --- Terminations: fall early, do not crawl for reward. ---
        self.terminations.base_height.params["minimum_height"] = 0.50
        self.terminations.bad_orientation = TerminationTermCfg(
            func=mdp.bad_orientation,
            params={"limit_angle": 0.8,
                    "asset_cfg": SceneEntityCfg("robot")})

        # --- Events: extremely narrow DR, no pushes. ---
        e = self.events
        e.reset_base.params["pose_range"] = {
            "x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.1, 0.1)}
        e.reset_base.params["velocity_range"] = {
            "x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0),
            "roll": (-0.05, 0.05), "pitch": (-0.05, 0.05),
            "yaw": (-0.05, 0.05)}
        e.reset_robot_joints.params["position_range"] = (0.95, 1.05)
        e.reset_robot_joints.params["velocity_range"] = (-0.05, 0.05)
        e.physics_material.params["static_friction_range"] = (0.8, 1.1)
        e.physics_material.params["dynamic_friction_range"] = (0.7, 1.0)
        e.physics_material.params["restitution_range"] = (0.0, 0.05)
        e.base_mass.params["mass_distribution_params"] = (-1.0, 1.0)
        e.link_mass.params["mass_distribution_params"] = (0.97, 1.03)
        e.actuator_gains.params["stiffness_distribution_params"] = (0.9, 1.1)
        e.actuator_gains.params["damping_distribution_params"] = (0.8, 1.25)
        # Off for Stage A (reintroduce one group at a time later):
        e.base_com = None
        e.joint_armature = None
        e.joint_friction = None
        e.push_robot = None

        # --- Observation noise: tiny (was v9/v10 wide). ---
        pol = self.observations.policy
        for term, amp in ((pol.base_lin_vel, 0.01),
                          (pol.base_ang_vel, 0.01),
                          (pol.projected_gravity, 0.005),
                          (pol.joint_pos, 0.002),
                          (pol.joint_vel, 0.02),
                          (pol.height_scan, 0.02)):
            if getattr(term, "noise", None) is not None:
                term.noise.n_min = -amp
                term.noise.n_max = amp

        # --- DelayedPD direction kept, delay narrowed to 0-1 step.
        # NOTE: actuator cfgs are shared with X2_CFG; this mutates
        # them for the whole process, which is fine because one
        # process runs one task. Stage B/D must set delay explicitly.
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, "max_delay"):
                actuator.min_delay = 0
                actuator.max_delay = 1


@configclass
class X2WalkEnvCfg(X2FlatEnvCfg):
    """v11 Stage B: flat walking. See README.

    v4 (2026-12-15, contingency): resume v3 latest checkpoint only
    if v3 final episode length stays well under the 400 mid
    criterion. v3 mid (iter 3582/4650): episode 177.98,
    bad_orientation 0.0126 (tilting fixed) but base_height
    termination 0.9912 -- upright vertical collapse to the 0.50 m
    minimum; single support only ~10% of steps, double support
    ~67%. v4 widens/strengthens height maintenance, adds a
    below-0.62 m height-floor penalty, and strengthens
    com_stance / single_support / double_support. Upright terms
    unchanged (they worked); interface unchanged.
    v3 (2026-12-15): resume v2 latest checkpoint. v2 mid-training
    (iter 2676) tracked velocity (error_vel_xy 0.0391) but fell:
    episode length 137.69, bad_orientation termination 0.8033,
    feet_clearance ~0; MuJoCo video showed torso leaning/swaying.
    v3 adds Li's gait guidance with arms LOCKED (15 DoF kept):
    waist counter-rotation vs leg split, COM shift onto stance
    foot, stronger upright/tilt penalties, alternating-gait terms
    up, alive 0.75, termination -8, commands narrowed 0.2-0.5.
    v2 (2026-12-15): resume Stage B v1 model_1749.pt
    (x2_walk/2026-12-15_11-55-43, logs under x2-isaaclab-task).
    v1 survived 1.00 but stood still (0.01 m/20 s); v2 fixes
    rewards (tracking 5.0, clamped forward progress, stillness
    tax, alive 0.5, standing 10%). Stage A origin:
    x2_stand/2026-12-15_09-51-57/model_250.pt.
    Same scene/sensors/obs (244)/actions (15) as Stage A; only
    commands, reward weights, DR ranges, obs noise and actuator
    delay change, widened one step from Stage A but kept well
    below v10. Stair/height/progress rewards stay OFF: Stage B
    pays for tracking a forward velocity command while staying
    alive and upright, nothing else.

    JOINT ORDER WARNING: ActionsCfg / observation joint terms do
    NOT set preserve_order, so Isaac Lab uses articulation order
    (left/right interleaved with waist; verified on Li's PC
    2026-12-15). Do NOT add preserve_order=True here: it would
    permute obs/action indices and invalidate every existing
    checkpoint resume. External consumers (export_onnx.py JSON,
    MuJoCo replay) must use the corrected articulation order.
    """

    def __post_init__(self):
        super().__post_init__()

        # --- Commands: forward-biased walking, 10% standing (v2). ---
        cmd = self.commands.base_velocity
        cmd.rel_standing_envs = 0.05  # arms-v5 anti stand-still  # arms-v4 curriculum  # v2: was 0.2
        cmd.ranges.lin_vel_x = (0.2, 0.45)  # arms-v5  # arms-v4: slower first  # v3: was 0.2-0.6, balance first
        cmd.ranges.lin_vel_y = (-0.05, 0.05)  # arms-v3: was +-0.1, forward focus (v4 drifted right)
        cmd.ranges.ang_vel_z = (-0.15, 0.15)  # arms-v3: was +-0.3, anti-circling
        cmd.resampling_time_range = (5.0, 10.0)

        # --- Rewards v3 (v2 tracking terms kept, gait/balance added): v1 stood still (0.01 m/20 s, vel error
        # == command): alive 1.0 + partial tracking kernel beat
        # walking. Now tracking dominates, forward progress pays
        # linearly capped at command, stillness under command is
        # taxed, alive halved. Resume model_1749 (standing base).
        r = self.rewards
        r.alive.weight = 0.15  # arms-v6 mc-rl: alive paid standing  # arms-v4  # v3: was 0.5, value survival more
        r.termination_penalty.weight = -10.0  # arms-v4  # v3: was -5.0
        r.forward_progress.weight = 3.0  # arms-v6  # arms-v5  # arms-v4
        r.stillness.weight = -2.0  # arms-v6  # arms-v5  # arms-v4
        r.track_lin_vel_xy.weight = 6.0  # arms-v5  # arms-v4
        r.track_lin_vel_xy.params["std"] = 0.316  # arms-v6 mc-rl tight kernel
        r.track_ang_vel_z.weight = 3.0  # arms-v3: was 1.5, v4 circled right (error_vel_yaw 0.5263)
        r.track_ang_vel_z.params["std"] = 0.15  # arms-v3: was 0.25, tighter heading
        r.swing_knee.weight = 2.0  # arms-v7 joint-motion doc  # arms-v5  # arms-v4: was destabilising  # arms-v3: swing knee into 0.6-0.9 rad band (Li: knee must drive leg)
        r.lateral_vel.weight = -4.0  # arms-v3: tax sideways drift (eval lateral mean 0.38 m)
        r.yaw_rate_error.weight = -3.0  # arms-v3: quadratic yaw gradient where exp kernel saturates
        r.base_height_maintenance.weight = 2.0  # arms-v4 anti-collapse  # Li v4 merged: was 0.5 (arms base had 1.0)
        r.base_height_maintenance.params["std"] = 0.10  # Li v4 merged: was 0.06 (arms base had 0.12)
        r.height_floor.weight = -20.0  # arms-v4 anti-collapse  # arms-v3: was -30; three stacked height terms over-constrained knee flexion, pelvis_drop -2 + maintenance 1.5 remain
        r.pelvis_drop.weight = -4.0  # arms-v4 anti-collapse  # Li v4 merged: linear penalty 0.66 m -> 0.50 m floor
        r.stance_knee.weight = -1.5  # Li v4 merged: stance knee past 0.60 rad drops pelvis
        # Moderate gait shaping (below v10 weights).
        r.feet_clearance.weight = 3.0  # arms-v7  # arms-v5  # arms-v4  # arms-v3: was 2.0, pair with swing-knee flexion
        r.feet_clearance.params["target_height"] = 0.08  # arms-v5  # arms-v4  # arms-v3: was 0.08, real step height
        r.feet_air_time.weight = 2.0  # arms-v7  # arms-v5  # arms-v4  # arms-v3: was 1.5, longer swing phase
        r.single_support.weight = 0.8  # Li v4 merged (arms-base v4 had 1.2)
        r.double_support.weight = -0.2  # Li v4 merged (arms-base v4 had -0.4)
        # v3 Li gait guidance, arms locked:
        r.waist_counter.weight = 0.15  # arms version: halved, real arms now counter-swing
        r.arm_counter.weight = 0.3  # shoulder pitch anti-phase vs opposite hip
        r.arm_deviation.weight = -0.5  # arms-v7 quiet shoulder_roll  # anti-windmill: shoulder deviation tax
        r.com_stance.weight = 0.5  # Li v4 merged (arms-base v4 had 0.8/std 0.12); std stays 0.10
        r.torso_tilt.weight = -3.0  # arms-v7  # sin^2 tilt penalty
        r.flat_orientation.weight = -8.0  # arms-v7 anti-tip  # v3: was -2.5 inherited
        r.ang_vel_xy.weight = -0.25  # v3: was -0.15 inherited
        r.feet_contact.weight = 0.0  # v2: both-feet-down pay fights stepping
        r.both_airborne.weight = -2.0  # v2: was -1.0
        # Upright + smooth (flat_orientation -2.5, ang_vel_xy
        # -0.15, action_rate -0.05, dof_acc -2.5e-7 inherited).
        r.lin_vel_z.weight = -2.0
        r.dof_torques.weight = -2e-5
        r.undesired_contacts.weight = -2.0  # feet-only contact
        r.joint_vel.weight = -0.0005
        # OFF: drift/horizontal-velocity penalties would fight
        # walking; stair/height/progress stay off until Stage C.
        r.base_drift.weight = 0.0
        r.horizontal_vel.weight = 0.0
        r.stair_progress.weight = 0.0
        r.height_gain.weight = 0.0
        r.low_progress.weight = 0.0

        # --- Terminations: same tight Stage A gates. ---
        self.terminations.base_height.params["minimum_height"] = 0.35  # arms-v6 mc-rl: allow crouch recovery
        self.terminations.bad_orientation = TerminationTermCfg(
            func=mdp.bad_orientation,
            params={"limit_angle": 0.8,
                    "asset_cfg": SceneEntityCfg("robot")})

        # --- Events: medium DR (wider than A, narrower than v10).
        e = self.events
        e.reset_base.params["pose_range"] = {
            "x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.2, 0.2)}
        e.reset_base.params["velocity_range"] = {
            "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05),
            "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1),
            "yaw": (-0.1, 0.1)}
        e.reset_robot_joints.params["position_range"] = (0.9, 1.1)
        e.reset_robot_joints.params["velocity_range"] = (-0.1, 0.1)
        e.physics_material.params["static_friction_range"] = (0.8, 1.1)  # arms-v4 narrow DR
        e.physics_material.params["dynamic_friction_range"] = (0.5, 1.1)
        e.physics_material.params["restitution_range"] = (0.0, 0.1)
        e.base_mass.params["mass_distribution_params"] = (-1.0, 1.0)  # arms-v4
        e.link_mass.params["mass_distribution_params"] = (0.94, 1.06)
        e.actuator_gains.params["stiffness_distribution_params"] = (0.9, 1.1)  # arms-v4
        e.actuator_gains.params["damping_distribution_params"] = (0.65, 1.6)
        # Reintroduced small (were off in Stage A, wide in v10):
        e.base_com.params["com_range"] = {
            "x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.01, 0.01)}
        e.joint_armature.params["armature_distribution_params"] = (0.0, 0.03)
        e.joint_friction.params["friction_distribution_params"] = (0.0, 0.15)
        # Small pushes (v10: every 5-10 s at +-0.5 m/s).
        e.push_robot.interval_range_s = (8.0, 12.0)
        e.push_robot.params["velocity_range"] = {
            "x": (-0.1, 0.1), "y": (-0.1, 0.1)}  # arms-v4 small pushes

        # --- Observation noise: moderate (A tiny, v10 wide). ---
        pol = self.observations.policy
        for term, amp in ((pol.base_lin_vel, 0.025),
                          (pol.base_ang_vel, 0.025),
                          (pol.projected_gravity, 0.01),
                          (pol.joint_pos, 0.005),
                          (pol.joint_vel, 0.05),
                          (pol.height_scan, 0.05)):
            if getattr(term, "noise", None) is not None:
                term.noise.n_min = -amp
                term.noise.n_max = amp

        # --- DelayedPD delay 0-2 steps (A: 0-1, v10: 0-3).
        # Actuator cfgs are shared with X2_CFG; mutating them is
        # fine because one process runs one task.
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, "max_delay"):
                actuator.min_delay = 0
                actuator.max_delay = 2
