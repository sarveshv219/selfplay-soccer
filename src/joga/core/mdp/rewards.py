"""Ball and feet reward terms shared by Joga skills (Table II).

The robot frame for ball terms is the **yaw frame** of the root link (pelvis):
the paper's p^b_ball is "in yaw frame". Observations use the full pelvis frame
(orcs pattern, PLAN.md D5); rewards keep the paper's frame.

Each function maps one Table II formula; the docstring quotes it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = [
    "action_rate_l2",
    "ball_pos_yaw",
    "ball_in_zone",
    "ball_vel_match",
    "ball_vel_along_cmd",
    "face_ball",
    "feet_too_close",
]

_ROBOT = SceneEntityCfg("robot")
_BALL = SceneEntityCfg("ball")


def action_rate_l2(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
    """mjlab's ``action_rate_l2`` for one action term: sum over its joints of
    (a_t - a_{t-1})^2, raw actions."""
    am = env.action_manager
    i = am.active_terms.index(action_name)
    a = sum(am.action_term_dim[:i])
    cols = slice(a, a + am.action_term_dim[i])
    return (am.action[:, cols] - am.prev_action[:, cols]).square().sum(dim=1)


def ball_pos_yaw(env: ManagerBasedRlEnv, ball_cfg: SceneEntityCfg = _BALL,
                 robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Ball centre relative to the pelvis, in the pelvis yaw frame -> (B, 3)."""
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    rel_w = ball.data.root_link_pos_w - robot.data.root_link_pos_w
    return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), rel_w)


def ball_in_zone(env: ManagerBasedRlEnv, target: tuple[float, float] = (0.2, 0.0),
                 sharpness: float = 1.0, ball_cfg: SceneEntityCfg = _BALL,
                 robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """exp(-sharpness ||p^b_ball,xy - target||^2). Table II uses target
    (0.2, 0) with sharpness 1, and (0.1, 0) with sharpness 6."""
    p = ball_pos_yaw(env, ball_cfg, robot_cfg)[:, :2]
    t = torch.tensor(target, device=p.device)
    return torch.exp(-sharpness * torch.sum(torch.square(p - t), dim=1))


def ball_vel_match(env: ManagerBasedRlEnv, command_name: str,
                   ball_cfg: SceneEntityCfg = _BALL) -> torch.Tensor:
    """exp(-||v_ball,xy - v_cmd,xy||^2), world frame."""
    v = env.scene[ball_cfg.name].data.root_link_lin_vel_w[:, :2]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    return torch.exp(-torch.sum(torch.square(v - cmd), dim=1))


def ball_vel_along_cmd(env: ManagerBasedRlEnv, command_name: str,
                       near_base: float = 0.4, near_per_speed: float = 0.25,
                       min_cmd_speed: float = 0.1, max_speed: float = 2.5,
                       ball_cfg: SceneEntityCfg = _BALL,
                       robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """I_near * clip(v_ball,xy . v_hat_cmd, 0, 2.5) / 2.5, with
    I_near = 1[||p_ball,xy - p_base,xy|| < 0.4 + 0.25 ||v_cmd||] * 1[||v_cmd|| > 0.1]."""
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    speed = torch.norm(cmd, dim=1)
    dist = torch.norm(ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2], dim=1)
    near = (dist < near_base + near_per_speed * speed) & (speed > min_cmd_speed)
    v_hat = cmd / speed.clamp(min=1e-6).unsqueeze(1)
    along = torch.sum(ball.data.root_link_lin_vel_w[:, :2] * v_hat, dim=1)
    return near.float() * along.clamp(0.0, max_speed) / max_speed


def face_ball(env: ManagerBasedRlEnv, ball_cfg: SceneEntityCfg = _BALL,
              robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """exp(-2 (1 - p_hat^b_ball,x)), p_hat = unit base-to-ball vector in the yaw
    frame, taken in xy (ASSUMPTIONS.md)."""
    p = ball_pos_yaw(env, ball_cfg, robot_cfg)[:, :2]
    p_hat_x = p[:, 0] / torch.norm(p, dim=1).clamp(min=1e-6)
    return torch.exp(-2.0 * (1.0 - p_hat_x))


def feet_too_close(env: ManagerBasedRlEnv, min_dist: float = 0.1, sharpness: float = 200.0,
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """1 - exp(-200 [0.1 - ||p_L,xy - p_R,xy||]_+^2). ``asset_cfg.site_names``
    must resolve to exactly the two foot sites."""
    feet = env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids, :2]
    assert feet.shape[1] == 2, "feet_too_close needs exactly two foot sites"
    gap = torch.norm(feet[:, 0] - feet[:, 1], dim=1)
    return 1.0 - torch.exp(-sharpness * torch.square((min_dist - gap).clamp(min=0.0)))
