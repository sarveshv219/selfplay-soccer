"""Strike command: one ball velocity per episode plus the strike detector.

The command is the shared world-frame ball velocity v_cmd (``core.commands``),
sampled once at reset: speed ~ U[speed_range] (edited in place by the speed
curriculum) and direction = robot heading + U[direction_range].

Strike detector (ASSUMPTIONS A27). I_pre flips 1 -> 0 at the first control
step in which (a) a foot hull touched the ball with force > ``contact_force``
in any physics substep of this or the previous ``touch_steps`` - 1 control
steps, and (b) the ball's horizontal speed at the end of the step exceeds
``speed_ratio`` x ||v_cmd||. (b) is the paper's eval threshold
(0.7 ||v_cmd||); (a) replaces its "within 0.5 m" with an actual foot touch,
so a shin or a push does not count. A touch may end one step before the
ball is fastest (measured: a ball fired into the foot was fast only at the
end of the step after the touch in 20% of envs), hence the 2-step memory.
I_win = 1 for the ``window_steps`` control steps after the strike.

Timing: the detector runs in ``_update_command``, after the step's rewards,
so the rewards of step t + 1 see the strike detected at the end of step t.
Envs reset in this step are skipped (their sensor history is pre-reset).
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

__all__ = ["StrikeCommand", "StrikeCommandCfg"]


class StrikeCommand(BallVelocityCommand):
    cfg: StrikeCommandCfg

    def __init__(self, cfg: StrikeCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.robot_name]
        n, dev = self.num_envs, self.device
        self.pre = torch.ones(n, dtype=torch.bool, device=dev)
        """I_pre: no strike yet this episode."""
        self.win_left = torch.zeros(n, dtype=torch.long, device=dev)
        """Control steps of I_win still to come."""
        self.steps_since = torch.full((n,), -1, dtype=torch.long, device=dev)
        """Control steps since the strike, -1 before it."""
        self.peak_speed = torch.zeros(n, device=dev)
        self.touch_age = torch.full((n,), NEVER, dtype=torch.long, device=dev)
        """Control steps since the last foot-ball touch (0 = this step)."""
        del self.metrics["error_ball_vel_xy"]
        self.metrics["struck"] = torch.zeros(n, device=dev)
        self.metrics["peak_speed_ratio"] = torch.zeros(n, device=dev)

    @property
    def win(self) -> torch.Tensor:
        """I_win as a bool tensor."""
        return self.win_left > 0

    def _update_metrics(self) -> None:
        speed = torch.norm(self.ball.data.root_link_lin_vel_w[:, :2], dim=1)
        self.peak_speed = torch.where(self.win, torch.maximum(self.peak_speed, speed),
                                      self.peak_speed)
        cmd = torch.norm(self.vel_command_w[:, :2], dim=1).clamp(min=1e-6)
        self.metrics["struck"] = (~self.pre).float()
        self.metrics["peak_speed_ratio"] = self.peak_speed / cmd

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Heading from the free joint's qpos: at reset this runs before the
        # forward pass, so root_link_quat_w is still the pre-reset pose.
        q = self.robot.data.data.qpos[env_ids][:, self.robot.data.indexing.free_joint_q_adr]
        w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        r = torch.empty(len(env_ids), device=self.device)
        speed = r.uniform_(*self.cfg.speed_range).clone()
        direction = heading + r.uniform_(*self.cfg.direction_range)
        self.vel_command_w[env_ids, 0] = speed * torch.cos(direction)
        self.vel_command_w[env_ids, 1] = speed * torch.sin(direction)
        self.vel_command_w[env_ids, 2] = 0.0
        self.pre[env_ids] = True
        self.win_left[env_ids] = 0
        self.steps_since[env_ids] = -1
        self.peak_speed[env_ids] = 0.0
        self.touch_age[env_ids] = NEVER

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is not None:  # reset path: state was cleared in _resample_command
            return
        live = self._env.episode_length_buf > 0
        forces = self._env.scene[self.cfg.foot_ball_sensor].data.force_history  # [B, N, H, 3]
        speed = torch.norm(self.ball.data.root_link_lin_vel_w[:, :2], dim=1)
        self.touch_age, kicked = kick_step(
            self.touch_age, foot_touched(forces, self.cfg.contact_force), live, speed,
            torch.norm(self.vel_command_w[:, :2], dim=1),
            touch_steps=self.cfg.touch_steps, speed_ratio=self.cfg.speed_ratio)
        strike = self.pre & kicked
        self.win_left = torch.where(strike, self.cfg.window_steps,
                                    (self.win_left - 1).clamp(min=0))
        self.steps_since = torch.where(~self.pre & live, self.steps_since + 1, self.steps_since)
        self.steps_since[strike] = 0
        self.peak_speed = torch.where(strike, speed, self.peak_speed)
        self.pre &= ~strike


@dataclass(kw_only=True)
class StrikeCommandCfg(BallVelocityCommandCfg):
    robot_name: str = "robot"
    direction_range: tuple[float, float] = (-math.pi / 4, math.pi / 4)
    """v_cmd direction relative to the robot heading at reset (rad). ASSUMPTIONS A26."""
    foot_ball_sensor: str = "foot_ball_contact"
    contact_force: float = 5.0
    """Foot-ball contact force (N) that counts as a touch (the paper's contact threshold)."""
    touch_steps: int = 2
    """A foot touch in the last this-many control steps counts (ASSUMPTIONS A27)."""
    speed_ratio: float = 0.7
    """Strike when ball speed > speed_ratio x ||v_cmd|| (paper's eval definition)."""
    window_steps: int = 10
    """I_win length in control steps (0.2 s). ASSUMPTIONS A27."""
    rel_standing_envs: float = 0.0
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    """Once per episode: only the reset resamples."""

    def build(self, env: ManagerBasedRlEnv) -> StrikeCommand:
        return StrikeCommand(self, env)
