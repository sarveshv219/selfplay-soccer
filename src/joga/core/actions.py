"""Joint-position action with torque-speed target clipping (Joga eqs. 9-10).

The policy outputs joint position targets q*; the actuator is MuJoCo's
position servo, tau = kp (q* - q) - kd qd. A real motor cannot deliver that
torque at speed, so every physics substep the target is clipped so the PD
torque the servo is about to produce stays inside the envelope

    tau <=  tau_bar (1 - clamp(r, 0, 1))
    tau >= -tau_bar (1 + clamp(r, -1, 0))        r = qd / qd_bar

(tau_bar stall torque, qd_bar no-load speed): torque in the direction of
motion fades linearly to zero at no-load speed, braking torque stays full.
Because tau is affine in q*, the envelope is an interval on q*:

    q* in [q + (tau_lo + kd qd) / kp,  q + (tau_hi + kd qd) / kp]

``apply_actions`` runs once per physics substep (mjlab
``ManagerBasedRlEnv.step``), on that substep's q and qd, which are the same
values MuJoCo then uses for the servo force.

Sources, read every substep so randomized values stay correct:
- kp, kd: ``actuator_gainprm[..., 0]`` and ``-actuator_biasprm[..., 2]``.
- tau_bar: ``actuator_forcerange[..., 1]`` (mjlab sets it from ``effort_limit``).
- qd_bar: config, regex over joint names -> rad/s (the robot asset supplies it).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = [
    "ActionDriver",
    "ActionDriverCfg",
    "ClippedJointPositionAction",
    "ClippedJointPositionActionCfg",
    "DrivenJointPositionAction",
    "DrivenJointPositionActionCfg",
    "ZeroDriverCfg",
    "torque_envelope",
    "clip_position_targets",
]


def torque_envelope(qd: torch.Tensor, tau_bar: torch.Tensor, qd_bar: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """(tau_lo, tau_hi) allowed at joint velocity ``qd``."""
    r = qd / qd_bar
    tau_hi = tau_bar * (1 - r.clamp(0, 1))
    tau_lo = -tau_bar * (1 + r.clamp(-1, 0))
    return tau_lo, tau_hi


def clip_position_targets(target: torch.Tensor, q: torch.Tensor, qd: torch.Tensor,
                          kp: torch.Tensor, kd: torch.Tensor,
                          tau_bar: torch.Tensor, qd_bar: torch.Tensor) -> torch.Tensor:
    """Clip ``target`` so kp (target - q) - kd qd lies in the torque envelope."""
    tau_lo, tau_hi = torque_envelope(qd, tau_bar, qd_bar)
    lo = q + (tau_lo + kd * qd) / kp
    hi = q + (tau_hi + kd * qd) / kp
    return torch.minimum(torch.maximum(target, lo), hi)


@dataclass(kw_only=True)
class ClippedJointPositionActionCfg(JointPositionActionCfg):
    no_load_speed: dict[str, float] = field(default_factory=dict)
    """Joint-name regex -> no-load speed qd_bar (rad/s). Must cover every
    controlled joint."""
    clip_enabled: bool = True
    """False reproduces mjlab's plain JointPositionAction (ablation)."""

    def build(self, env: ManagerBasedRlEnv) -> ClippedJointPositionAction:
        return ClippedJointPositionAction(self, env)


class ClippedJointPositionAction(JointPositionAction):
    cfg: ClippedJointPositionActionCfg

    def __init__(self, cfg: ClippedJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        self._sim = env.sim

        # Global ctrl id of the actuator driving each controlled joint.
        joint_to_ctrl: dict[int, int] = {}
        for act in self._entity.actuators:
            for j, c in zip(act.target_ids.tolist(), act.global_ctrl_ids.tolist(), strict=True):
                joint_to_ctrl[j] = c
        missing = [n for j, n in zip(self._target_ids.tolist(), self._target_names, strict=True)
                   if j not in joint_to_ctrl]
        if missing:
            raise ValueError(f"no actuator drives joints {missing}")
        self._ctrl_ids = torch.tensor([joint_to_ctrl[j] for j in self._target_ids.tolist()],
                                      device=self.device, dtype=torch.long)

        idx, names, speeds = resolve_matching_names_values(cfg.no_load_speed, self._target_names)
        if len(idx) != self.action_dim:
            uncovered = sorted(set(self._target_names) - set(names))
            raise ValueError(f"no_load_speed does not cover joints {uncovered}")
        self._qd_bar = torch.zeros(self.action_dim, device=self.device)
        self._qd_bar[idx] = torch.tensor(speeds, device=self.device)

    def clip_terms(self) -> dict[str, torch.Tensor]:
        """kp, kd, tau_bar per (env or broadcast world, controlled joint)."""
        m = self._sim.model
        return {
            "kp": m.actuator_gainprm[:, self._ctrl_ids, 0],
            "kd": -m.actuator_biasprm[:, self._ctrl_ids, 2],
            "tau_bar": m.actuator_forcerange[:, self._ctrl_ids, 1],
            "qd_bar": self._qd_bar,
        }

    def apply_actions(self) -> None:
        if not self.cfg.clip_enabled:
            super().apply_actions()
            return
        data = self._entity.data
        encoder_bias = data.encoder_bias[:, self._target_ids]
        target = self._processed_actions - encoder_bias
        target = clip_position_targets(
            target, data.joint_pos[:, self._target_ids], data.joint_vel[:, self._target_ids],
            **self.clip_terms(),
        )
        self._entity.set_joint_position_target(target, joint_ids=self._target_ids)


# ---------------------------------------------------------------------------
# Driven joint-position action: an entity controlled from inside the env
# ---------------------------------------------------------------------------

class ActionDriver(abc.ABC):
    """Produces raw joint-position actions for a driven entity, once per policy
    step, before physics. It may read ``env.obs_buf`` (the observations of the
    previous step's end, i.e. what a policy would have acted on)."""

    def __init__(self, cfg: ActionDriverCfg, env: ManagerBasedRlEnv, action_dim: int):
        self.cfg, self.env, self.action_dim = cfg, env, action_dim

    @abc.abstractmethod
    def __call__(self) -> torch.Tensor:
        """Raw actions [num_envs, action_dim] (before scale/offset)."""

    def reset(self, env_ids: torch.Tensor | slice | None) -> None:  # noqa: B027
        """Clear per-env state. Default: none."""


@dataclass(kw_only=True)
class ActionDriverCfg(abc.ABC):
    @abc.abstractmethod
    def build(self, env: ManagerBasedRlEnv, action_dim: int) -> ActionDriver: ...


class _ZeroDriver(ActionDriver):
    def __call__(self) -> torch.Tensor:
        return torch.zeros(self.env.num_envs, self.action_dim, device=self.env.device)


@dataclass(kw_only=True)
class ZeroDriverCfg(ActionDriverCfg):
    """Raw action 0 = hold the default pose (with ``use_default_offset``)."""

    def build(self, env: ManagerBasedRlEnv, action_dim: int) -> ActionDriver:
        return _ZeroDriver(self, env, action_dim)


@dataclass(kw_only=True)
class DrivenJointPositionActionCfg(ClippedJointPositionActionCfg):
    """A clipped joint-position term whose actions come from ``driver``, not
    from the agent. It reports ``action_dim = 0`` to the action manager, so the
    agent's action vector, ``last_action`` and action-rate penalties are
    exactly those of a single-robot env."""

    driver: ActionDriverCfg = field(default_factory=ZeroDriverCfg)

    def build(self, env: ManagerBasedRlEnv) -> DrivenJointPositionAction:
        return DrivenJointPositionAction(self, env)


class DrivenJointPositionAction(ClippedJointPositionAction):
    cfg: DrivenJointPositionActionCfg

    def __init__(self, cfg: DrivenJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        self.joint_dim = self._action_dim
        """Controlled joints (the driver's output width)."""
        self.driver = cfg.driver.build(env, self.joint_dim)
        self._driven = True

    @property
    def action_dim(self) -> int:
        return 0 if getattr(self, "_driven", False) else self._action_dim

    def process_actions(self, actions: torch.Tensor) -> None:
        assert actions.shape[1] == 0, "a driven term takes no agent actions"
        super().process_actions(self.driver())

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self.driver.reset(env_ids)
