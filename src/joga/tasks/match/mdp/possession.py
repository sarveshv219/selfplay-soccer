"""Possession state for the zero-sum possession reward and the loose-ball gate
of the approach shaping (PLAN.md §4 MS, ASSUMPTIONS A34).

A robot *has* the ball when its foot hull made the last foot touch AND the
ball is within ``radius`` (xy) of its base. A step in which both robots touch
leaves the last toucher unchanged. Implemented as a command term only for its
per-step update hook (after the forward pass); ``command`` is
(mine, theirs, loose) as floats for the learner. Rewards computed in step t
see the state updated at the end of step t - 1 (mjlab computes rewards before
commands).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from joga.core.mdp.kick import foot_touched

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["NOBODY", "ME", "THEM", "Possession", "PossessionCfg"]

NOBODY, ME, THEM = 0, 1, 2


class Possession(CommandTerm):
    cfg: PossessionCfg

    def __init__(self, cfg: PossessionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.ball = env.scene[cfg.ball_name]
        self.me, self.them = env.scene[cfg.robot_name], env.scene[cfg.other_name]
        self.last = torch.full((self.num_envs,), NOBODY, dtype=torch.long, device=self.device)
        self.state = torch.zeros(self.num_envs, 3, device=self.device)
        self.state[:, 2] = 1.0
        self.metrics["mine"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["theirs"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.state

    def _update_metrics(self) -> None:
        n = float(self._env.max_episode_length)
        self.metrics["mine"] += self.state[:, 0] / n
        self.metrics["theirs"] += self.state[:, 1] / n

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.last[env_ids] = NOBODY
        self.state[env_ids] = torch.tensor([0.0, 0.0, 1.0], device=self.device)

    def restart(self, env_ids: torch.Tensor) -> None:
        """Mid-episode kickoff: the ball is loose again (metrics keep counting)."""
        self._resample_command(env_ids)

    def award(self, env_ids: torch.Tensor, entity: str) -> None:
        """Mid-episode restart with ``entity``'s ball: it has possession while near."""
        self._resample_command(env_ids)
        self.last[env_ids] = ME if entity == self.cfg.robot_name else THEM

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is not None:
            return
        live = self._env.episode_length_buf > 0
        f = self.cfg.contact_force
        t_me = foot_touched(self._env.scene[self.cfg.my_sensor].data.force_history, f) & live
        t_them = foot_touched(self._env.scene[self.cfg.their_sensor].data.force_history, f) & live
        self.last = torch.where(t_me & ~t_them, ME, torch.where(t_them & ~t_me, THEM, self.last))
        b = self.ball.data.root_link_pos_w[:, :2]
        near_me = torch.norm(b - self.me.data.root_link_pos_w[:, :2], dim=1) < self.cfg.radius
        near_them = torch.norm(b - self.them.data.root_link_pos_w[:, :2], dim=1) < self.cfg.radius
        mine = (self.last == ME) & near_me
        theirs = (self.last == THEM) & near_them
        self.state = torch.stack([mine, theirs, ~mine & ~theirs], dim=1).float()


@dataclass(kw_only=True)
class PossessionCfg(CommandTermCfg):
    ball_name: str
    robot_name: str = "robot"
    other_name: str = "opp"
    my_sensor: str = "foot_ball_contact"
    their_sensor: str = "opp_foot_ball_contact"
    radius: float = 0.5
    contact_force: float = 5.0
    resampling_time_range: tuple[float, float] = (1e9, 1e9)

    def build(self, env: ManagerBasedRlEnv) -> Possession:
        return Possession(self, env)
