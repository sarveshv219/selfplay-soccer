"""1v1 rewards for the learner (PLAN.md §4 MS, ASSUMPTIONS A34).

mjlab multiplies every term by its weight and by the step dt, so a per-event
reward of R uses weight R / dt (see ``env_cfg``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

from joga.tasks.match.mdp.possession import ME
from joga.tasks.match.mdp.terminations import ball_out, goal_scored

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg

__all__ = ["ApproachBallPotential", "goal", "possession", "put_ball_out", "termination"]


def goal(env: ManagerBasedRlEnv, side: int, goal_line_x: float, goal_width: float,
         goal_height: float, ball_radius: float, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """1.0 on the step the ball enters the goal at ``side`` (+1: the learner
    scores, -1: it concedes; the sign of the reward is in the weight)."""
    return goal_scored(env, side, goal_line_x, goal_width, goal_height, ball_radius,
                       ball_cfg).float()


def put_ball_out(env: ManagerBasedRlEnv, command_name: str, **out_kw) -> torch.Tensor:
    """1.0 on the step the ball goes out of play after this robot's foot touched it last."""
    return (ball_out(env, **out_kw)
            & (env.command_manager.get_term(command_name).last == ME)).float()


def possession(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Zero-sum: +1 while the learner has the ball, -1 while the opponent has it."""
    s = env.command_manager.get_command(command_name)
    return s[:, 0] - s[:, 1]


class ApproachBallPotential(ManagerTermBase):
    """Potential-based shaping gamma Phi(s') - Phi(s) with
    Phi = -scale * d_xy(ball, base) while the learner does not have the ball
    (loose or the opponent's), 0 while it does. Of the potential-based form, so
    it leaves the optimal policy unchanged (Ng, Harada & Russell 1999). The
    first step of an episode, and the step after a mid-episode kickoff
    (``restart``: the teleport is not the learner's doing), give 0."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.prev = torch.zeros(env.num_envs, device=env.device)
        self.valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.valid[env_ids if env_ids is not None else slice(None)] = False

    def restart(self, env_ids: torch.Tensor) -> None:
        self.valid[env_ids] = False

    def __call__(self, env: ManagerBasedRlEnv, command_name: str, scale: float, gamma: float,
                 ball_cfg: SceneEntityCfg, robot_cfg: SceneEntityCfg) -> torch.Tensor:
        not_mine = 1.0 - env.command_manager.get_command(command_name)[:, 0]
        d = torch.norm(env.scene[ball_cfg.name].data.root_link_pos_w[:, :2]
                       - env.scene[robot_cfg.name].data.root_link_pos_w[:, :2], dim=1)
        phi = -scale * d * not_mine
        r = torch.where(self.valid, gamma * phi - self.prev, torch.zeros_like(phi))
        self.prev = phi
        self.valid[:] = True
        return r


def termination(env: ManagerBasedRlEnv, term_name: str) -> torch.Tensor:
    """1.0 on the step termination term ``term_name`` fired (e.g. the learner fell)."""
    return env.termination_manager.get_term(term_name).float()
