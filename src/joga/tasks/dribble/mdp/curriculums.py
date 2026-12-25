"""Dribble curricula.

- Command resampling interval (paper Table IV): 7 s @0 -> [5, 7] s @10k ->
  [3, 7] s @14k -> [2, 8] s @18k PPO iterations.

Stages are given in iterations and converted with the runner's
``num_steps_per_env`` (one iteration = that many env steps per env), the same
convention as mjlab's ``commands_vel`` (``step: 5000 * 24``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["ResampleStage", "command_resample_interval"]


class ResampleStage(TypedDict):
    iteration: int
    interval_s: tuple[float, float]


def command_resample_interval(env: ManagerBasedRlEnv, env_ids: torch.Tensor,
                              command_name: str, stages: list[ResampleStage],
                              steps_per_iteration: int) -> dict[str, torch.Tensor]:
    """Set the command's ``resampling_time_range`` to the latest stage reached."""
    del env_ids
    cfg = env.command_manager.get_term(command_name).cfg
    for stage in stages:
        if env.common_step_counter >= stage["iteration"] * steps_per_iteration:
            cfg.resampling_time_range = stage["interval_s"]
    return {"resample_min_s": torch.tensor(cfg.resampling_time_range[0]),
            "resample_max_s": torch.tensor(cfg.resampling_time_range[1])}

