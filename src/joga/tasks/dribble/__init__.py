"""Register the dribble task with mjlab.

  Joga-Dribble    M0 scaffold (G1 flat velocity + ball); the Joga task lands in M2

One agent exists (``joga.core.rl``), so the id does not name it.
"""

from functools import partial

from joga.core.registry import register_all
from joga.core.rl import joga_agent_cfg
from joga.tasks.dribble.env_cfg import dribble_env_cfg

_TASKS = (
    ("Joga-Dribble", dribble_env_cfg, partial(joga_agent_cfg, "joga_dribble")),
)

SKIP_REASON: dict[str, str] = register_all(_TASKS)
"""{task_id: why it could not register}. Empty when every task registered."""
