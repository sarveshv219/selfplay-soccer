"""Strike curricula (paper Table IV).

- Commanded ball speed: ``speed_range`` of the strike command, stepped by PPO
  iteration.
- Ball-in-zone weight: mjlab's ``reward_curriculum`` (no code here).

Stages are given in iterations and converted with the runner's
``num_steps_per_env``, as in the dribble curriculum.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["SpeedStage", "command_speed"]


class SpeedStage(TypedDict):
    iteration: int
    speed: tuple[float, float]


def command_speed(env: ManagerBasedRlEnv, env_ids: torch.Tensor, command_name: str,
                  stages: list[SpeedStage], steps_per_iteration: int) -> dict[str, torch.Tensor]:
    """Set the command's ``speed_range`` to the latest stage reached."""
    del env_ids
    cfg = env.command_manager.get_term(command_name).cfg
    for stage in stages:
        if env.common_step_counter >= stage["iteration"] * steps_per_iteration:
            cfg.speed_range = stage["speed"]
    return {"speed_min": torch.tensor(cfg.speed_range[0]),
            "speed_max": torch.tensor(cfg.speed_range[1])}
