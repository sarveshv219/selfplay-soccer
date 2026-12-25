"""Strike-only terminations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

__all__ = ["after_strike"]


def after_strike(env: ManagerBasedRlEnv, command_name: str, duration_s: float) -> torch.Tensor:
    """``duration_s`` after the strike. Used as a time-out: the episode is cut
    short to keep the kicked ball near the env, not because it failed
    (ASSUMPTIONS A29)."""
    since = env.command_manager.get_term(command_name).steps_since  # type: ignore[attr-defined]
    return since >= round(duration_s / env.step_dt)
