"""Strike-only reward terms (Table II, passing/shooting column).

I_pre and I_win come from the ``StrikeCommand`` named by ``command_name``.
The shared ball terms (``joga.core.mdp``) are reused and gated here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from joga.core import mdp

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from joga.tasks.strike.mdp.commands import StrikeCommand

__all__ = ["ball_contact_count", "ball_exit_velocity", "ball_in_strike_zone", "face_ball_pre",
           "stay_still_after_kick", "time_to_kick"]

_BALL = SceneEntityCfg("ball")
_ROBOT = SceneEntityCfg("robot")


def _term(env: ManagerBasedRlEnv, command_name: str) -> StrikeCommand:
    return env.command_manager.get_term(command_name)  # type: ignore[return-value]


def ball_exit_velocity(env: ManagerBasedRlEnv, command_name: str, delta_z: float,
                       ball_cfg: SceneEntityCfg = _BALL) -> torch.Tensor:
    """I_win exp(-||v_ball,xy - v_cmd||^2 - delta_z v_ball,z^2). delta_z = 0
    shoots, 0.2 passes (penalizes loft). ASSUMPTIONS A28 (reading of the
    v_z term)."""
    term = _term(env, command_name)
    v = env.scene[ball_cfg.name].data.root_link_lin_vel_w
    err = torch.sum(torch.square(v[:, :2] - term.command[:, :2]), dim=1)
    return term.win.float() * torch.exp(-err - delta_z * torch.square(v[:, 2]))


def ball_in_strike_zone(env: ManagerBasedRlEnv, command_name: str,
                        target: tuple[float, float] = (0.1, 0.0), sharpness: float = 6.0,
                        ball_cfg: SceneEntityCfg = _BALL) -> torch.Tensor:
    """I_pre exp(-6 ||p^b_ball,xy - (0.1, 0)||^2)."""
    pre = _term(env, command_name).pre.float()
    return pre * mdp.ball_in_zone(env, target=target, sharpness=sharpness, ball_cfg=ball_cfg)


def face_ball_pre(env: ManagerBasedRlEnv, command_name: str,
                  ball_cfg: SceneEntityCfg = _BALL) -> torch.Tensor:
    """I_pre exp(-2 (1 - p_hat^b_ball,x))."""
    return _term(env, command_name).pre.float() * mdp.face_ball(env, ball_cfg=ball_cfg)


def stay_still_after_kick(env: ManagerBasedRlEnv, command_name: str,
                          robot_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """(1 - I_pre) exp(-2 ||v_base,xy||)."""
    post = (~_term(env, command_name).pre).float()
    v = env.scene[robot_cfg.name].data.root_link_lin_vel_w[:, :2]
    return post * torch.exp(-2.0 * torch.norm(v, dim=1))


def time_to_kick(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """I_pre (weighted negative: a cost per step before the strike)."""
    return _term(env, command_name).pre.float()


def ball_contact_count(env: ManagerBasedRlEnv, sensor_name: str,
                       force_threshold: float = 5.0) -> torch.Tensor:
    """sum_l 1[max_k ||F_k,l|| > threshold]: links l (the sensor's primaries)
    whose contact with the ball exceeded the threshold in any physics substep
    k of this control step (needs ``history_length`` = decimation)."""
    f = env.scene[sensor_name].data.force_history  # [B, N, H, 3]
    return (torch.norm(f, dim=-1).amax(dim=-1) > force_threshold).sum(dim=1).float()
