"""Shared MDP terms (task-blind). Skill-specific terms live in
``joga.tasks.<skill>.mdp``."""

from joga.core.mdp.events import reset_ball_ahead
from joga.core.mdp.observations import (
    ball_ang_vel_b,
    ball_lin_vel_b,
    ball_pos_b,
    command_xy,
    heading_cos_sin,
)
from joga.core.mdp.rewards import (
    action_rate_l2,
    ball_in_zone,
    ball_pos_yaw,
    ball_vel_along_cmd,
    ball_vel_match,
    face_ball,
    feet_too_close,
)
from joga.core.mdp.terminations import ball_too_far

__all__ = [
    "action_rate_l2", "ball_ang_vel_b", "ball_in_zone", "ball_lin_vel_b", "ball_pos_b", "ball_pos_yaw",
    "ball_too_far", "ball_vel_along_cmd", "ball_vel_match", "command_xy", "face_ball",
    "feet_too_close", "heading_cos_sin", "reset_ball_ahead",
]
