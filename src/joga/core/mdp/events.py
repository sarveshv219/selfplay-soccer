"""Ball reset events shared by Joga skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["reset_ball_ahead"]

_ROBOT = SceneEntityCfg("robot")
_BALL = SceneEntityCfg("ball")


def reset_ball_ahead(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    distance_range: tuple[float, float],
    lateral_range: tuple[float, float] = (0.0, 0.0),
    spawn_z: float = 0.125,
    ball_cfg: SceneEntityCfg = _BALL,
    robot_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """Place the ball at rest ``distance`` ahead of and ``lateral`` left of the
    robot's (already reset) root, along its heading. Must run after the robot's
    reset event (events run in cfg order). ``spawn_z`` is the ball-centre
    height: radius 0.11 + 1 cm max terrain noise + 0.5 cm clearance.

    The robot pose is read from its free joint's ``qpos``, not
    ``root_link_pos_w``: the latter is derived (``xpos``) and stays stale
    until the next forward pass, so right after the robot's reset it still
    holds the pre-reset pose (caught by an env-level reset test)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    n = len(env_ids)
    dist = torch.empty(n, device=env.device).uniform_(*distance_range)
    lat = torch.empty(n, device=env.device).uniform_(*lateral_range)
    root = robot.data.data.qpos[env_ids][:, robot.data.indexing.free_joint_q_adr]
    forward = quat_apply(root[:, 3:7], torch.tensor([[1.0, 0.0, 0.0]], device=env.device)
                         .expand(n, 3))
    heading = torch.atan2(forward[:, 1], forward[:, 0])
    c, s = torch.cos(heading), torch.sin(heading)
    pos = root[:, 0:3].clone()
    pos[:, 0] += c * dist - s * lat
    pos[:, 1] += s * dist + c * lat
    pos[:, 2] = spawn_z
    quat = torch.zeros(n, 4, device=env.device)
    quat[:, 0] = 1.0
    ball.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=1), env_ids=env_ids)
    ball.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)
