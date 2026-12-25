"""1v1 match MDP terms."""

from joga.tasks.match.mdp.events import face_ball, reset_ball_uniform
from joga.tasks.match.mdp.observations import (
    field_pose,
    goals_yaw,
    opponent_yaw,
    selector_command_history,
)
from joga.tasks.match.mdp.possession import Possession, PossessionCfg
from joga.tasks.match.mdp.presence import (
    OpponentPresence,
    opponent_present,
    park_absent,
    presence_ramp,
    when_present,
)
from joga.tasks.match.mdp.referee import COUNTS, FreeKick, Referee, Respawn
from joga.tasks.match.mdp.rewards import (
    ApproachBallPotential,
    goal,
    possession,
    put_ball_out,
    termination,
)
from joga.tasks.match.mdp.selector import (
    DRIBBLE,
    SHOOT,
    SkillSelector,
    SkillSelectorCfg,
)
from joga.tasks.match.mdp.skills import (
    RuleBotDriverCfg,
    SkillPair,
    TeacherAction,
    kl_gate,
)
from joga.tasks.match.mdp.terminations import ball_out, goal_scored

__all__ = [
    "COUNTS", "DRIBBLE", "SHOOT", "ApproachBallPotential", "FreeKick", "Referee", "Respawn",
    "face_ball", "Possession", "PossessionCfg",
    "RuleBotDriverCfg", "SkillPair", "SkillSelector", "SkillSelectorCfg", "TeacherAction",
    "ball_out", "field_pose", "goal", "goal_scored", "goals_yaw", "kl_gate", "opponent_yaw",
    "OpponentPresence", "opponent_present", "park_absent", "presence_ramp", "when_present",
    "possession", "put_ball_out", "reset_ball_uniform", "selector_command_history", "termination",
]
