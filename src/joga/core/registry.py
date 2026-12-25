"""Task registration that survives missing optional data.

Every row registers independently and a missing-data failure becomes an entry
in the returned dict, so a DSC task without its state bank never breaks MJLab
discovery for the other tasks.

    SKIP_REASON = register_all(_TASKS)   # {} when everything registered
"""

from __future__ import annotations

from typing import Iterable

from mjlab.tasks.registry import register_mjlab_task

__all__ = ["TaskRow", "register_all", "MISSING_DATA"]

MISSING_DATA = (FileNotFoundError, NotADirectoryError, OSError)
"""What "the data is not here yet" looks like. Anything else is a real bug and
propagates — a typo in a cfg must not masquerade as a missing file."""

TaskRow = tuple
"""(task_id, env_cfg factory taking `play=`, rl_cfg factory taking nothing[, runner class])."""


def register_all(rows: Iterable[TaskRow]) -> dict[str, str]:
    """Register each row; return {task_id: reason} for the ones that could not."""
    skipped: dict[str, str] = {}
    for task_id, env_cfg, rl_cfg, *runner in rows:
        try:
            register_mjlab_task(
                task_id=task_id,
                env_cfg=env_cfg(),
                play_env_cfg=env_cfg(play=True),
                rl_cfg=rl_cfg(),
                runner_cls=runner[0] if runner else None,
            )
        except MISSING_DATA as e:
            skipped[task_id] = f"{type(e).__name__}: {e}"
    return skipped
