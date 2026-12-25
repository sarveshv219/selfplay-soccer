"""1v1 kickoff (ASSUMPTIONS A32)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["face_ball", "reset_ball_uniform"]


def reset_ball_uniform(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                       x_range: tuple[float, float], y_range: tuple[float, float],
                       spawn_z: float, ball_cfg: SceneEntityCfg) -> None:
    """Ball at rest, uniform in a world-frame box around the centre spot (all
    env origins are 0 in the arena)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ball = env.scene[ball_cfg.name]
    n = len(env_ids)
    pose = torch.zeros(n, 7, device=env.device)
    pose[:, 0] = torch.empty(n, device=env.device).uniform_(*x_range)
    pose[:, 1] = torch.empty(n, device=env.device).uniform_(*y_range)
    pose[:, 2] = spawn_z
    pose[:, 3] = 1.0
    ball.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    ball.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)


def face_ball(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, yaw_noise: float,
              robot_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg) -> None:
    """Turn the (already reset) robot to face the (already reset) ball, plus
    U[-yaw_noise, yaw_noise]. Reads both poses from qpos (fresh after their
    reset writes); must run after both reset events."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
    rq = robot.data.data.qpos[env_ids][:, robot.data.indexing.free_joint_q_adr]
    bq = ball.data.data.qpos[env_ids][:, ball.data.indexing.free_joint_q_adr]
    d = bq[:, :2] - rq[:, :2]
    yaw = torch.atan2(d[:, 1], d[:, 0])
    yaw = yaw + torch.empty_like(yaw).uniform_(-yaw_noise, yaw_noise)
    pose = rq[:, :7].clone()
    pose[:, 3] = torch.cos(yaw / 2)
    pose[:, 4:6] = 0.0
    pose[:, 6] = torch.sin(yaw / 2)
    robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
