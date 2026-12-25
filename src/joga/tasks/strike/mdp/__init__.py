"""Strike-only MDP terms (shooting; passing is the same factory with delta_z)."""

from joga.tasks.strike.mdp.commands import StrikeCommand, StrikeCommandCfg
from joga.tasks.strike.mdp.curriculums import SpeedStage, command_speed
from joga.tasks.strike.mdp.events import reset_from_bank
from joga.tasks.strike.mdp.rewards import (
    ball_contact_count,
    ball_exit_velocity,
    ball_in_strike_zone,
    face_ball_pre,
    stay_still_after_kick,
    time_to_kick,
)
from joga.tasks.strike.mdp.terminations import after_strike

__all__ = [
    "SpeedStage", "StrikeCommand", "StrikeCommandCfg", "after_strike", "ball_contact_count",
    "ball_exit_velocity", "ball_in_strike_zone", "command_speed", "face_ball_pre",
    "reset_from_bank", "stay_still_after_kick", "time_to_kick",
]
