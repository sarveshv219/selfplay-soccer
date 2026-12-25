"""Register the 1v1 match tasks with mjlab (PLAN.md §4 MS, option A).

  Joga-Match         learner vs the rule bot (frozen dribble + shoot)
  Joga-Match-Zero    learner vs an opponent holding its default pose (MS-a/b checks)
  Joga-Match-Self    one policy plays and learns from both robots (A38)

Agent: Table I PPO + the teacher term (``joga.core.rl.TeacherPPO``), the
actor warm-started from the dribble skill (PLAN.md MS).

Both are skipped until the frozen skill checkpoints are in
``$JOGA_DATA_ROOT/skills/{dribble,shoot}.pt``.
"""

from functools import partial

from joga.core.registry import register_all
from joga.core.rl import SelfPlayRunner
from joga.tasks.match.env_cfg import match_agent_cfg, match_env_cfg, self_play_agent_cfg

_TASKS = (
    ("Joga-Match", partial(match_env_cfg, opponent="rule_bot"),
     partial(match_agent_cfg, "joga_match")),
    ("Joga-Match-Zero", partial(match_env_cfg, opponent="zero"),
     partial(match_agent_cfg, "joga_match_zero")),
    ("Joga-Match-Self", partial(match_env_cfg, opponent="self"), self_play_agent_cfg,
     SelfPlayRunner),
)

SKIP_REASON: dict[str, str] = register_all(_TASKS)
"""{task_id: why it could not register}. Empty when every task registered."""
