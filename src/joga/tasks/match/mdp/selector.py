"""Rule-bot skill selector (PLAN.md §4 MS): picks dribble or shoot for one
robot and fills that skill's world-frame ball-velocity command.

The same term serves two roles: for the opponent its command drives the frozen
skill that moves the robot; for the learner it only defines the KL teacher's
target. All thresholds are ASSUMPTIONS A33.

Per control step (``_update_command``, after the forward pass):

  SHOOT    -> stay until the kick is detected + ``recover_s``, or ``max_shoot_s``
              passes without a kick; then DRIBBLE with a ``cooldown_s`` cooldown.
  DRIBBLE  -> SHOOT when all hold: ball in the strike-ready zone (yaw frame),
              ball->goal direction within ``shoot_arc`` of the heading, ball->goal
              distance < ``shoot_dist``, cooldown over. The shoot command is
              ball->aim point at ``shoot_speed``, frozen for the SHOOT phase.
  DRIBBLE command: ball->aim point at the dribble speed, recomputed each step.

The aim point (a spot on the attacked goal line, y ~ U[+-aim_y]) and the
dribble speed (~ U[dribble_speed_range]) are drawn per env on every (re)start,
so the opponent's line of attack varies between kickoffs.

The command fed to the frozen skills keeps its own 3-frame history (oldest ->
newest, mjlab's flattening), refilled with the new command on a mode switch and
on reset and on ``restart`` (a mid-episode kickoff or respawn), so a frozen
skill always sees a clean step change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from joga.core.commands import BallVelocityCommand, BallVelocityCommandCfg
from joga.core.mdp.kick import NEVER, foot_touched, kick_step

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["DRIBBLE", "SHOOT", "SkillSelector", "SkillSelectorCfg"]

DRIBBLE, SHOOT = 0, 1


class SkillSelector(BallVelocityCommand):
    cfg: SkillSelectorCfg

    def __init__(self, cfg: SkillSelectorCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.robot_name]
        n, dev = self.num_envs, self.device
        self.goal_xy = torch.zeros(n, 2, device=dev)
        """Aim point on the attacked goal line, per env."""
        self.goal_xy[:, 0] = cfg.attack_sign * cfg.goal_line_x
        self.dribble_speed = torch.full((n,), cfg.dribble_speed_range[0], device=dev)
        self.restarted = torch.zeros(n, dtype=torch.bool, device=dev)
        """Set by ``restart``; the next update refills the command history."""
        self.mode = torch.full((n,), DRIBBLE, dtype=torch.long, device=dev)
        self.switched = torch.zeros(n, dtype=torch.bool, device=dev)
        """Mode changed at this step's update."""
        self.steps_in_mode = torch.zeros(n, dtype=torch.long, device=dev)
        self.kick_age = torch.full((n,), -1, dtype=torch.long, device=dev)
        """Control steps since the kick in the current SHOOT phase, -1 before it."""
        self.cooldown = torch.zeros(n, dtype=torch.long, device=dev)
        self.touch_age = torch.full((n,), NEVER, dtype=torch.long, device=dev)
        self.shoot_cmd = torch.zeros(n, 2, device=dev)
        self.cmd_hist = torch.zeros(n, cfg.history, 2, device=dev)
        dt = env.step_dt
        self._recover = round(cfg.recover_s / dt)
        self._max_shoot = round(cfg.max_shoot_s / dt)
        self._cooldown = round(cfg.cooldown_s / dt)
        del self.metrics["error_ball_vel_xy"]
        for k in ("shoot_frac", "kicks", "shoot_timeouts"):
            self.metrics[k] = torch.zeros(n, device=dev)

    def _update_metrics(self) -> None:
        """Metrics are advanced in ``_update_command`` (per control step only)."""

    # -- geometry -----------------------------------------------------------

    def _ball_to_goal(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(unit direction, distance) from the ball to the aim point."""
        d = self.goal_xy - self.ball.data.root_link_pos_w[:, :2]
        dist = torch.norm(d, dim=1)
        return d / dist.clamp(min=1e-6).unsqueeze(1), dist

    def ready_to_shoot(self) -> torch.Tensor:
        """The DRIBBLE -> SHOOT geometry test, without the cooldown."""
        c = self.cfg
        rel_w = self.ball.data.root_link_pos_w - self.robot.data.root_link_pos_w
        h = self.robot.data.heading_w
        cos, sin = torch.cos(h), torch.sin(h)
        bx = cos * rel_w[:, 0] + sin * rel_w[:, 1]  # yaw frame
        by = -sin * rel_w[:, 0] + cos * rel_w[:, 1]
        in_zone = (bx >= c.zone_x[0]) & (bx <= c.zone_x[1]) & (by.abs() <= c.zone_y)
        u, dist = self._ball_to_goal()
        ang = torch.atan2(u[:, 1], u[:, 0]) - h
        ang = torch.atan2(torch.sin(ang), torch.cos(ang))
        return in_zone & (ang.abs() <= c.shoot_arc) & (dist < c.shoot_dist)

    # -- command term -------------------------------------------------------

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        c, k = self.cfg, len(env_ids)
        self.goal_xy[env_ids, 1] = torch.empty(k, device=self.device).uniform_(-c.aim_y, c.aim_y)
        self.dribble_speed[env_ids] = torch.empty(k, device=self.device).uniform_(
            *c.dribble_speed_range)
        self.mode[env_ids] = DRIBBLE
        self.steps_in_mode[env_ids] = 0
        self.kick_age[env_ids] = -1
        self.cooldown[env_ids] = 0
        self.touch_age[env_ids] = NEVER
        self.switched[env_ids] = False

    def restart(self, env_ids: torch.Tensor) -> None:
        """Mid-episode kickoff or respawn: DRIBBLE from scratch with a new aim
        and speed. Metrics keep counting; the command and its history are
        rewritten at the next update (state written this step is not yet
        forwarded, so it cannot be read here)."""
        self._resample_command(env_ids)
        self.restarted[env_ids] = True

    def _write(self, mask: torch.Tensor) -> None:
        u, _ = self._ball_to_goal()
        cmd = torch.where((self.mode == SHOOT).unsqueeze(1), self.shoot_cmd,
                          u * self.dribble_speed.unsqueeze(1))
        self.vel_command_w[mask, :2] = cmd[mask]
        self.vel_command_w[mask, 2] = 0.0

    def _push_history(self, fresh: torch.Tensor) -> None:
        """Advance the command history; ``fresh`` envs get all frames = now."""
        cur = self.vel_command_w[:, :2]
        rolled = torch.cat([self.cmd_hist[:, 1:], cur.unsqueeze(1)], dim=1)
        filled = cur.unsqueeze(1).expand_as(self.cmd_hist)
        self.cmd_hist = torch.where(fresh.view(-1, 1, 1), filled, rolled)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is not None:  # explicit reset(): state cleared, set the first command
            mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            mask[env_ids] = True
            self._write(mask)
            self.cmd_hist[env_ids] = self.vel_command_w[env_ids, :2].unsqueeze(1)
            return
        c = self.cfg
        live = self._env.episode_length_buf > 0
        shoot = self.mode == SHOOT
        # Kick detection (the shoot skill's definition, against its own command speed).
        forces = self._env.scene[c.foot_ball_sensor].data.force_history
        speed = torch.norm(self.ball.data.root_link_lin_vel_w[:, :2], dim=1)
        self.touch_age, kicked = kick_step(
            self.touch_age, foot_touched(forces, c.contact_force), live, speed,
            torch.full_like(speed, c.shoot_speed),
            touch_steps=c.touch_steps, speed_ratio=c.speed_ratio)
        new_kick = shoot & kicked & (self.kick_age < 0)
        self.kick_age = torch.where(shoot & (self.kick_age >= 0), self.kick_age + 1, self.kick_age)
        self.kick_age[new_kick] = 0
        self.steps_in_mode += 1
        timeout = shoot & (self.kick_age < 0) & (self.steps_in_mode >= self._max_shoot)
        done = shoot & (self.kick_age >= self._recover)
        to_dribble = live & (timeout | done)
        self.cooldown = (self.cooldown - 1).clamp(min=0)
        to_shoot = live & ~shoot & (self.cooldown == 0) & self.ready_to_shoot()
        u, _ = self._ball_to_goal()
        self.shoot_cmd = torch.where(to_shoot.unsqueeze(1), u * c.shoot_speed, self.shoot_cmd)
        self.mode = torch.where(to_shoot, SHOOT, torch.where(to_dribble, DRIBBLE, self.mode))
        self.switched = to_shoot | to_dribble
        self.steps_in_mode[self.switched] = 0
        self.kick_age[to_shoot] = -1
        self.cooldown[to_dribble] = self._cooldown
        self.metrics["kicks"] += new_kick.float()
        self.metrics["shoot_timeouts"] += timeout.float()
        self.metrics["shoot_frac"] += (self.mode == SHOOT).float() / self._max_episode_steps()
        self._write(torch.ones_like(live))
        self._push_history(~live | self.switched | self.restarted)
        self.restarted[:] = False

    def _max_episode_steps(self) -> float:
        return float(self._env.max_episode_length)


@dataclass(kw_only=True)
class SkillSelectorCfg(BallVelocityCommandCfg):
    robot_name: str = "robot"
    attack_sign: int = 1
    """+1 attacks the +x goal, -1 the -x goal."""
    goal_line_x: float = 3.0
    foot_ball_sensor: str = "foot_ball_contact"
    history: int = 3
    """Frames of command history fed to the frozen skills (their actor's)."""
    # Switching (ASSUMPTIONS A33).
    zone_x: tuple[float, float] = (0.1, 0.8)
    zone_y: float = 0.25
    shoot_arc: float = math.pi / 4
    shoot_dist: float = 3.0
    recover_s: float = 0.5
    max_shoot_s: float = 1.5
    cooldown_s: float = 0.5
    # Commands.
    dribble_speed_range: tuple[float, float] = (1.5, 1.5)
    shoot_speed: float = 8.0
    aim_y: float = 0.0
    """Aim point y ~ U[-aim_y, aim_y] on the attacked goal line (0 = centre)."""
    # Kick detector (the strike skill's, A27).
    contact_force: float = 5.0
    touch_steps: int = 2
    speed_ratio: float = 0.7
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    rel_standing_envs: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> SkillSelector:
        return SkillSelector(self, env)
