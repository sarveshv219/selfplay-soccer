"""Frozen dribble + shoot run on one robot's skill-layout observations: the
rule-bot opponent (a driver of the opponent's action term) and the learner's
KL teacher (an observation term). Both pick the skill from a ``SkillSelector``
(PLAN.md §4 MS).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from joga.core.actions import ActionDriver, ActionDriverCfg
from joga.core.rl import FrozenActor
from joga.tasks.match.mdp.presence import opponent_present
from joga.tasks.match.mdp.selector import SHOOT

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.observation_manager import ObservationTermCfg

__all__ = ["RuleBotDriverCfg", "SkillPair", "TeacherAction", "kl_gate"]


class SkillPair:
    """The two frozen skills; ``act(obs, mode)`` picks per env."""

    def __init__(self, dribble_ckpt: str, shoot_ckpt: str, device: str | torch.device):
        self.dribble = FrozenActor(dribble_ckpt, device)
        self.shoot = FrozenActor(shoot_ckpt, device)

    def act(self, obs: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
        return torch.where((mode == SHOOT).unsqueeze(1), self.shoot(obs), self.dribble(obs))


class _RuleBotDriver(ActionDriver):
    cfg: RuleBotDriverCfg

    def __init__(self, cfg: RuleBotDriverCfg, env: ManagerBasedRlEnv, action_dim: int):
        super().__init__(cfg, env, action_dim)
        self.skills = SkillPair(cfg.dribble_ckpt, cfg.shoot_ckpt, env.device)

    def __call__(self) -> torch.Tensor:
        obs = self.env.obs_buf[self.cfg.obs_group]
        mode = self.env.command_manager.get_term(self.cfg.selector).mode
        present = opponent_present(self.env, self.cfg.presence).unsqueeze(1)
        return self.skills.act(obs, mode) * present  # absent: hold the default pose


@dataclass(kw_only=True)
class RuleBotDriverCfg(ActionDriverCfg):
    dribble_ckpt: str
    shoot_ckpt: str
    obs_group: str = "opp_in"
    """Skill-layout obs of the driven robot (computed at the previous step's end)."""
    selector: str = "opp_skill"
    presence: str = "opp_presence"
    """The ``OpponentPresence`` event."""

    def build(self, env: ManagerBasedRlEnv, action_dim: int) -> ActionDriver:
        return _RuleBotDriver(self, env, action_dim)


def kl_gate(env: ManagerBasedRlEnv, robot: str, ball: str, max_dist: float,
            max_bearing: float, max_ball_speed: float) -> torch.Tensor:
    """1 where the frozen skills were trained on states like this one (ball
    within ``max_dist`` m, within ``max_bearing`` rad of the heading, slower
    than ``max_ball_speed`` m/s), else 0 -> [B]. ASSUMPTIONS A35."""
    r, b = env.scene[robot], env.scene[ball]
    d = b.data.root_link_pos_w[:, :2] - r.data.root_link_pos_w[:, :2]
    bearing = torch.atan2(d[:, 1], d[:, 0]) - r.data.heading_w
    bearing = torch.atan2(torch.sin(bearing), torch.cos(bearing))
    speed = torch.norm(b.data.root_link_lin_vel_w[:, :2], dim=1)
    ok = (torch.norm(d, dim=1) < max_dist) & (bearing.abs() < max_bearing) & (speed < max_ball_speed)
    return ok.float()


class TeacherAction:
    """Observation term -> [B, action_dim + 1]: the selected frozen skill's mean
    action on the learner's skill-layout obs, then the KL gate. It reads group
    ``obs_group``, which must come earlier in the observation cfg so its history
    already holds this step's frame (``compute_group`` without a history update
    then just reads it)."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
        p = cfg.params
        self.skills = SkillPair(p["dribble_ckpt"], p["shoot_ckpt"], env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        pass

    def __call__(self, env: ManagerBasedRlEnv, dribble_ckpt: str, shoot_ckpt: str,
                 obs_group: str, selector: str, gate: dict) -> torch.Tensor:
        del dribble_ckpt, shoot_ckpt
        if not hasattr(env, "observation_manager"):  # shape probe while the manager is built
            return torch.zeros(env.num_envs, self.skills.dribble.action_dim + 1,
                               device=env.device)
        obs = env.observation_manager.compute_group(obs_group, update_history=False)
        mode = env.command_manager.get_term(selector).mode
        return torch.cat([self.skills.act(obs, mode), kl_gate(env, **gate).unsqueeze(1)], dim=1)
