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

Ascent only is the project scope, hence the inverted terrain:
every direction away from the centre platform goes up.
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
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab.envs.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import terrain_levels_vel

from . import mdp as x2_mdp
from .robot_cfg import LEG_WAIST_JOINTS, X2_CFG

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
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=LEG_WAIST_JOINTS,
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
        base_ang_vel = ObservationTermCfg(func=mdp.base_ang_vel)
        projected_gravity = ObservationTermCfg(func=mdp.projected_gravity)
        velocity_commands = ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_WAIST_JOINTS)})
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_WAIST_JOINTS)})
        actions = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_base = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
            "velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1),
                               "z": (-0.1, 0.1), "roll": (-0.1, 0.1),
                               "pitch": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
        },
    )
    reset_robot_joints = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.9, 1.1), "velocity_range": (-0.1, 0.1)},
    )
    # Domain randomization (basics; widen after flat walking works).
    physics_material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.6, 1.2),
            "dynamic_friction_range": (0.5, 1.0),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )
    base_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="pelvis"),
            "mass_distribution_params": (-2.0, 4.0),
            "operation": "add",
        },
    )
    push_robot = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )


@configclass
class RewardsCfg:
    track_lin_vel_xy = RewardTermCfg(
        func=mdp.track_lin_vel_xy_exp, weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5})
    track_ang_vel_z = RewardTermCfg(
        func=mdp.track_ang_vel_z_exp, weight=0.5,
        params={"command_name": "base_velocity", "std": 0.5})
    lin_vel_z = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-1.0)
    dof_torques = RewardTermCfg(func=mdp.joint_torques_l2, weight=-1e-5)
    dof_acc = RewardTermCfg(func=mdp.joint_acc_l2, weight=-1e-7)
    action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01)
    dof_pos_limits = RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0)
    undesired_contacts = RewardTermCfg(
        func=mdp.undesired_contacts, weight=-1.0,
        params={"threshold": 1.0,
                "sensor_cfg": SceneEntityCfg(
                    "body_contact", body_names=".*")})
    feet_clearance = RewardTermCfg(
        func=x2_mdp.feet_clearance, weight=0.5,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES),
                "asset_cfg": SceneEntityCfg("robot", body_names=FEET_BODIES),
                "target_height": 0.10})
    feet_contact = RewardTermCfg(
        func=x2_mdp.feet_contact, weight=0.1,
        params={"sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names=FEET_BODIES)})
    # Zero on flat (height term ~0), active value comes from stairs cfg.
    stair_progress = RewardTermCfg(func=x2_mdp.stair_progress, weight=0.0)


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
            platform_width=2.0,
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
        self.rewards.stair_progress.weight = 1.0
        self.rewards.feet_clearance.params["target_height"] = 0.16
        # Terrain-level curriculum back on.
        self.curriculum.terrain_levels = CurriculumTermCfg(
            func=terrain_levels_vel)
