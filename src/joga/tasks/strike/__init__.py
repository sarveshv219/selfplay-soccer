"""Register the strike tasks with mjlab.

  Joga-Shoot       standing resets only (paper's pretraining stage)
  Joga-Shoot-Dsc   half the episodes start from the dribble state bank
                   (pretraining and DSC fine-tuning in one run, ASSUMPTIONS
                   A30); skipped until ``joga-collect-bank`` has written it

Passing is the same factory with ``skill="pass"``; it is not registered
while the self-play plan does not need it.
"""

from functools import partial

from joga.core.registry import register_all
from joga.core.rl import joga_agent_cfg
from joga.tasks.strike.env_cfg import BANK_FRACTION, strike_env_cfg

_TASKS = (
    ("Joga-Shoot", partial(strike_env_cfg, skill="shoot"),
     partial(joga_agent_cfg, "joga_shoot")),
    ("Joga-Shoot-Dsc", partial(strike_env_cfg, skill="shoot", bank_fraction=BANK_FRACTION),
     partial(joga_agent_cfg, "joga_shoot_dsc")),
)

SKIP_REASON: dict[str, str] = register_all(_TASKS)
"""{task_id: why it could not register}. Empty when every task registered."""
