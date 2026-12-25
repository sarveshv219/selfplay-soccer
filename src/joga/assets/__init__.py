"""Scene assets: the FIFA ball, Joga's G1 (foot ball-hulls) and the
scene-level foot-ball contact wiring (PLAN.md §3)."""

from joga.assets.ball import (
    BALL_BODY_NAME,
    BALL_GEOM_NAME,
    ball_entity_cfg,
)
from joga.assets.contacts import (
    FOOT_BALL_PAIR_NAMES,
    foot_ball_contacts,
    foot_ball_pair_names,
)
from joga.assets.g1 import (
    FOOT_BALL_HULLS,
    FOOT_BODIES,
    FOOT_SITES,
    G1_NO_LOAD_SPEED,
    TORSO_ANG_VEL_SENSOR,
    TORSO_UPVECTOR_SENSOR,
    joga_g1_robot_cfg,
)

__all__ = [
    "BALL_BODY_NAME", "BALL_GEOM_NAME", "FOOT_BALL_HULLS", "FOOT_BALL_PAIR_NAMES",
    "FOOT_BODIES", "FOOT_SITES", "G1_NO_LOAD_SPEED", "TORSO_ANG_VEL_SENSOR",
    "TORSO_UPVECTOR_SENSOR", "ball_entity_cfg", "foot_ball_contacts", "foot_ball_pair_names", "joga_g1_robot_cfg",
]
