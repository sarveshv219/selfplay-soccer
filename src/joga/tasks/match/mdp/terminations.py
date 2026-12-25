"""Goal and out of play (ASSUMPTIONS A32, A39)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["ball_out", "goal_scored"]


def goal_scored(env: ManagerBasedRlEnv, side: int, goal_line_x: float, goal_width: float,
                goal_height: float, ball_radius: float, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """Ball wholly over the goal line at the ``side`` (+1 / -1) end, inside the
    mouth (|y| < width/2, centre below the wall top) -> bool [B]."""
    p = env.scene[ball_cfg.name].data.root_link_pos_w
    over = side * p[:, 0] > goal_line_x + ball_radius
    return over & (p[:, 1].abs() < goal_width / 2) & (p[:, 2] < goal_height)


def ball_out(env: ManagerBasedRlEnv, goal_line_x: float, touch_line_y: float, goal_width: float,
             goal_height: float, ball_radius: float, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """Ball wholly over a touchline or goal line, and no goal (or below the floor)
    -> bool [B]."""
    p = env.scene[ball_cfg.name].data.root_link_pos_w
    over = ((p[:, 0].abs() > goal_line_x + ball_radius)
            | (p[:, 1].abs() > touch_line_y + ball_radius) | (p[:, 2] < -0.5))
    kw = (goal_line_x, goal_width, goal_height, ball_radius, ball_cfg)
    return over & ~goal_scored(env, +1, *kw) & ~goal_scored(env, -1, *kw)
