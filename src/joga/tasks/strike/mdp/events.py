"""Mixed reset: a fraction of episodes start from the dribble state bank.

``reset_from_bank`` runs after the standing reset (``reset_base``,
``reset_robot_joints``, ``reset_ball``; events run in cfg order). For each
reset env, with probability ``fraction``, it overwrites the robot and ball
with a uniformly sampled bank entry placed at the xy and yaw that
``reset_base`` just sampled (paper eq. 8). The rest keep the standing start.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from joga.tasks.strike.state_bank import from_heading_frame, load_bank

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg

__all__ = ["reset_from_bank"]


class reset_from_bank:
    """Class term: loads the bank onto the env's device once."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        self.bank = load_bank(cfg.params["bank_path"], device=env.device)
        self.size = len(self.bank["base_z"])
        self.last_from_bank = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        """Which envs' current episode started from the bank (for eval/logging)."""

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, bank_path: str,
                 fraction: float, ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),  # noqa: B008
                 robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
                 ) -> None:
        del bank_path
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        pick = torch.rand(len(env_ids), device=env.device) < fraction
        self.last_from_bank[env_ids] = pick
        ids = env_ids[pick]
        if len(ids) == 0:
            return
        robot, ball = env.scene[robot_cfg.name], env.scene[ball_cfg.name]
        # Pose from qpos: root_link_* is stale until the next forward pass.
        root = robot.data.data.qpos[ids][:, robot.data.indexing.free_joint_q_adr]
        w, x, y, z = root[:, 3], root[:, 4], root[:, 5], root[:, 6]
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        k = torch.randint(0, self.size, (len(ids),), device=env.device)
        state = from_heading_frame({f: v[k] for f, v in self.bank.items()}, root[:, :2], yaw)
        robot.write_root_state_to_sim(state["robot_root"], env_ids=ids)
        robot.write_joint_state_to_sim(state["joint_pos"], state["joint_vel"], env_ids=ids)
        ball.write_root_state_to_sim(state["ball_root"], env_ids=ids)
