"""Opponent present or absent, per env (PLAN.md §4 MS, ASSUMPTIONS A36).

Why. The frozen skills that teach the learner were trained alone; with the rule
bot on the pitch they fall ~4 times per 20 s, without it ~0.6 (notes/MS.md). So
the learner is taught without an opponent, and the opponent is phased in once
the teacher is off.

``OpponentPresence`` is a reset event holding ``present`` [B]. Env i plays its
next episode with the opponent iff (i + 0.5) / num_envs < ``prob``. The split is
by env index, not drawn per episode: episodes with an opponent end sooner (more
falls), so a per-episode draw would give them a smaller share of the training
steps than ``prob``.

An absent opponent is parked outside the arena holding its default pose (raw
action 0), is never respawned, and reads as all zeros in the learner's
observations. Zeros cannot occur for a real opponent (cos^2 + sin^2 = 1).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg

__all__ = ["OpponentPresence", "opponent_present", "park_absent", "presence_ramp",
           "when_present"]


class OpponentPresence(ManagerTermBase):
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        n = env.num_envs
        self.rank = (torch.arange(n, device=env.device) + 0.5) / n
        self.present = torch.ones(n, dtype=torch.bool, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                 prob: float) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.present[ids] = self.rank[ids] < prob


def opponent_present(env: ManagerBasedRlEnv, event_name: str) -> torch.Tensor:
    """bool [B]: this env's current episode has an opponent."""
    return env.event_manager.get_term_cfg(event_name).func.present


def park_absent(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, event_name: str,
                park_xy: tuple[float, float], robot_cfg: SceneEntityCfg) -> None:
    """Move absent opponents to ``park_xy``, upright and at rest. Runs after the
    opponent's reset events (it keeps their root height and joint state)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids[~opponent_present(env, event_name)[env_ids]]
    if len(ids) == 0:
        return
    robot = env.scene[robot_cfg.name]
    pose = robot.data.data.qpos[ids][:, robot.data.indexing.free_joint_q_adr].clone()
    pose[:, 0], pose[:, 1] = park_xy
    pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim(torch.zeros(len(ids), 6, device=env.device),
                                          env_ids=ids)


def when_present(env: ManagerBasedRlEnv, event_name: str, func, **params) -> torch.Tensor:
    """Observation term ``func(env, **params)`` [B, D], zeroed where the opponent is absent."""
    return func(env, **params) * opponent_present(env, event_name).unsqueeze(1)


def presence_ramp(env: ManagerBasedRlEnv, env_ids: torch.Tensor, event_name: str,
                  start_iter: int, end_iter: int,
                  steps_per_iteration: int) -> dict[str, torch.Tensor]:
    """Curriculum: ``prob`` 0 until ``start_iter``, then linear to 1 at ``end_iter``.
    Counts env steps, which mjlab saves in and restores from checkpoints."""
    del env_ids
    it = env.common_step_counter / steps_per_iteration
    prob = min(max((it - start_iter) / (end_iter - start_iter), 0.0), 1.0)
    env.event_manager.get_term_cfg(event_name).params["prob"] = prob
    return {"prob": torch.tensor(prob)}
