"""Ball observation terms, in the robot's root-link (pelvis) frame.

Adapted from orcs ``tasks/uolm/mdp/observations.py`` (``object_pose_b``,
``object_twist_b``), minus the orientation: a uniform sphere's orientation
carries no information. As in orcs, velocities are the ball's *world*
velocity expressed in the pelvis frame (rotated, not made relative to the
robot's own motion).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, subtract_frame_transforms

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["ball_pos_b", "ball_lin_vel_b", "ball_ang_vel_b", "heading_cos_sin", "command_xy"]

_ROBOT = SceneEntityCfg("robot")


def ball_pos_b(env: ManagerBasedRlEnv, ball_cfg: SceneEntityCfg,
               robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Ball centre in the pelvis frame -> (B, 3)."""
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    pos_b, _ = subtract_frame_transforms(
        robot.data.root_link_pos_w, robot.data.root_link_quat_w, ball.data.root_link_pos_w)
    return pos_b


def ball_lin_vel_b(env: ManagerBasedRlEnv, ball_cfg: SceneEntityCfg,
                   robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Ball world linear velocity, expressed in the pelvis frame -> (B, 3)."""
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    return quat_apply_inverse(robot.data.root_link_quat_w, ball.data.root_link_lin_vel_w)


def ball_ang_vel_b(env: ManagerBasedRlEnv, ball_cfg: SceneEntityCfg,
                   robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Ball world angular velocity (spin), expressed in the pelvis frame -> (B, 3)."""
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    return quat_apply_inverse(robot.data.root_link_quat_w, ball.data.root_link_ang_vel_w)


def heading_cos_sin(env: ManagerBasedRlEnv, robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Robot world-frame heading as (cos, sin) -> (B, 2). The actor gets it
    because v_cmd is world-frame (paper: "robot world-frame heading")."""
    h = env.scene[robot_cfg.name].data.heading_w
    return torch.stack([torch.cos(h), torch.sin(h)], dim=1)


def command_xy(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """The xy part of a world-frame command -> (B, 2) (v_cmd is 2-D in the
    paper; the command's third slot is a zero kept for mjlab's gates)."""
    return env.command_manager.get_command(command_name)[:, :2]
