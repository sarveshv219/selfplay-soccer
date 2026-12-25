"""Ball terminations shared by Joga skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["ball_too_far"]


def ball_too_far(env: ManagerBasedRlEnv, max_dist: float,
                 ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),  # noqa: B008
                 robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
                 ) -> torch.Tensor:
    """Horizontal ball-pelvis distance above ``max_dist`` (ball lost)."""
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    d = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
    return torch.norm(d, dim=1) > max_dist
