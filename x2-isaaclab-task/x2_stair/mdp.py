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
    return outward_vel + 2.0 * torch.clamp(vel_w[:, 2], min=0.0)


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
