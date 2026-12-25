"""1v1 observation terms (PLAN.md §4 MS).

Game block of the student actor, per robot and mirrored: every robot sees the
pitch as if it attacked +x (``attack_sign`` = -1 rotates the world by pi about
the centre spot), so one network can play either side. Plus the selector's
command history, which replaces the skill command in the frozen skills' input,
and the KL teacher's output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["field_pose", "goals_yaw", "opponent_yaw", "selector_command_history"]

_ROBOT, _OPP = SceneEntityCfg("robot"), SceneEntityCfg("opp")


def _yaw_frame(env: ManagerBasedRlEnv, robot: str, p_w: torch.Tensor) -> torch.Tensor:
    """World xy points [B, 2] into the robot's yaw frame (origin at the base)."""
    r = env.scene[robot]
    d = p_w - r.data.root_link_pos_w[:, :2]
    h = r.data.heading_w
    c, s = torch.cos(h), torch.sin(h)
    return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], dim=1)


def field_pose(env: ManagerBasedRlEnv, attack_sign: int,
               robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Own mirrored field pose (x, y, cos h, sin h) -> [B, 4]."""
    r = env.scene[robot_cfg.name]
    xy = r.data.root_link_pos_w[:, :2] * attack_sign
    h = r.data.heading_w + (0.0 if attack_sign > 0 else torch.pi)
    return torch.cat([xy, torch.cos(h).unsqueeze(1), torch.sin(h).unsqueeze(1)], dim=1)


def goals_yaw(env: ManagerBasedRlEnv, attack_sign: int, goal_line_x: float,
              robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """Attacked then defended goal centre in the robot's yaw frame -> [B, 4]."""
    n, dev = env.num_envs, env.device
    att = torch.tensor([attack_sign * goal_line_x, 0.0], device=dev).expand(n, 2)
    return torch.cat([_yaw_frame(env, robot_cfg.name, att),
                      _yaw_frame(env, robot_cfg.name, -att)], dim=1)


def opponent_yaw(env: ManagerBasedRlEnv, robot_cfg: SceneEntityCfg = _ROBOT,
                 other_cfg: SceneEntityCfg = _OPP) -> torch.Tensor:
    """The other robot as a point: position (2) and world velocity (2) in my yaw
    frame, and its heading relative to mine as cos/sin (2) -> [B, 6]."""
    me, other = env.scene[robot_cfg.name], env.scene[other_cfg.name]
    pos = _yaw_frame(env, robot_cfg.name, other.data.root_link_pos_w[:, :2])
    h = me.data.heading_w
    c, s = torch.cos(h), torch.sin(h)
    v = other.data.root_link_lin_vel_w[:, :2]
    vel = torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], dim=1)
    dh = other.data.heading_w - h
    return torch.cat([pos, vel, torch.cos(dh).unsqueeze(1), torch.sin(dh).unsqueeze(1)], dim=1)


def selector_command_history(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """The selector's 3-frame command history, oldest -> newest, flattened ->
    [B, 6]: the same layout as the skill actor's ``command`` term with
    history 3 (mjlab flattens a term's history oldest-first)."""
    term = env.command_manager.get_term(command_name)
    return term.cmd_hist.flatten(1)
