"""Kick detection shared by every skill that hits the ball (ASSUMPTIONS A27).

A kick is the first control step in which (a) a foot hull touched the ball
with force > ``contact_force`` in any physics substep of this or the previous
``touch_steps`` - 1 control steps, and (b) the ball's horizontal speed at the
end of the step exceeds ``speed_ratio`` x the commanded speed. The touch
memory exists because a ball fired into the foot was fast only at the end of
the step after the touch in 20% of envs (measured in the kick tests, ASSUMPTIONS A27).
"""

from __future__ import annotations

import torch

__all__ = ["NEVER", "foot_touched", "kick_step"]

NEVER = 1 << 30
"""``touch_age`` value meaning "no touch yet"."""


def foot_touched(force_history: torch.Tensor, contact_force: float) -> torch.Tensor:
    """Any foot-hull contact above ``contact_force`` (N) in any slot and any
    substep of this control step. ``force_history``: [B, N, H, 3] -> bool [B]."""
    return (torch.norm(force_history, dim=-1) > contact_force).flatten(1).any(dim=1)


def kick_step(touch_age: torch.Tensor, touched: torch.Tensor, live: torch.Tensor,
              ball_speed_xy: torch.Tensor, cmd_speed: torch.Tensor, *,
              touch_steps: int, speed_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the touch memory one control step and test for a kick.

    Returns ``(touch_age, kicked)``; ``touch_age`` = control steps since the
    last touch (0 = this step). ``live`` masks envs whose sensor history is
    pre-reset (episode step 0). ``kicked`` is not latched: callers that want
    "first kick only" AND it with their own not-yet-kicked flag."""
    touch_age = torch.where(touched & live, 0, touch_age + 1)
    recent = touch_age < touch_steps
    fast = ball_speed_xy > speed_ratio * cmd_speed
    return touch_age, live & recent & fast
