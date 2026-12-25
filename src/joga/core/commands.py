"""World-frame ball-velocity command v_cmd, shared by every Joga skill.

The command is the 3-vector (vx_w, vy_w, 0): world-frame ball velocity in xy
plus a zero third slot. The zero slot is deliberate: mjlab's G1 regularizers
(``feet_clearance``, ``feet_swing_height``, ``feet_slip``, ``soft_landing``,
``variable_posture``) read ``command[:, :2]`` as linear and ``command[:, 2]``
as angular velocity and gate on ``norm(command[:, :2]) + |command[:, 2]|``,
so with this layout their gate is exactly I_cmd = 1[||v_cmd|| > threshold].

Sampling at each resample: with probability ``rel_standing_envs`` the command
is zero; otherwise speed ~ U[speed_range] and world heading ~
U[heading_range]. ``resampling_time_range`` may be edited in place by a
curriculum (it is read at every resample).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

__all__ = ["BallVelocityCommand", "BallVelocityCommandCfg"]


class BallVelocityCommand(CommandTerm):
    cfg: BallVelocityCommandCfg

    def __init__(self, cfg: BallVelocityCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.ball = env.scene[cfg.ball_name]
        self.vel_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["error_ball_vel_xy"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_w

    def _update_metrics(self) -> None:
        max_command_step = self.cfg.resampling_time_range[1] / self._env.step_dt
        err = torch.norm(self.vel_command_w[:, :2] - self.ball.data.root_link_lin_vel_w[:, :2],
                         dim=-1)
        self.metrics["error_ball_vel_xy"] += err / max_command_step

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        r = torch.empty(n, device=self.device)
        speed = r.uniform_(*self.cfg.speed_range).clone()
        heading = r.uniform_(*self.cfg.heading_range).clone()
        standing = r.uniform_(0.0, 1.0) < self.cfg.rel_standing_envs
        speed[standing] = 0.0
        self.vel_command_w[env_ids, 0] = speed * torch.cos(heading)
        self.vel_command_w[env_ids, 1] = speed * torch.sin(heading)
        self.vel_command_w[env_ids, 2] = 0.0

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        del env_ids  # world-frame command is constant between resamples

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        env_indices = visualizer.get_env_indices(self.num_envs)
        if not env_indices:
            return
        cmd = self.vel_command_w.cpu().numpy()
        pos = self.ball.data.root_link_pos_w.cpu().numpy()
        vel = self.ball.data.root_link_lin_vel_w.cpu().numpy()
        z = self.cfg.viz_z_offset
        for i in env_indices:
            start = pos[i] + [0.0, 0.0, z]
            visualizer.add_arrow(start, start + [cmd[i, 0], cmd[i, 1], 0.0],
                                 color=(0.2, 0.2, 0.8, 0.7), width=0.015)
            visualizer.add_arrow(start, start + [vel[i, 0], vel[i, 1], 0.0],
                                 color=(0.0, 0.7, 1.0, 0.7), width=0.015)


@dataclass(kw_only=True)
class BallVelocityCommandCfg(CommandTermCfg):
    ball_name: str = "ball"
    speed_range: tuple[float, float] = (0.0, 2.0)
    """||v_cmd|| range (m/s) when not standing. ASSUMPTIONS.md."""
    heading_range: tuple[float, float] = (-math.pi, math.pi)
    """World-frame direction range (rad)."""
    rel_standing_envs: float = 0.1
    """Probability that a resample gives the zero command."""
    viz_z_offset: float = 0.3

    def build(self, env: ManagerBasedRlEnv) -> BallVelocityCommand:
        return BallVelocityCommand(self, env)
