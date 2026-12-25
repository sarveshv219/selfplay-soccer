"""Scene-level foot-ball contact wiring (Joga Table V).

Both pieces cross entities (robot and ball), so they are applied to the
assembled scene spec through ``SceneCfg.spec_fn``, where every name carries
its entity prefix (``robot/``, ``ball/``).

- ``<exclude>`` ball body vs each foot body: removes every *dynamic* contact
  between the ball and the foot body, i.e. the 7 sole capsules.
- ``<pair>`` foot hull vs ball geom: explicit pairs bypass contype/conaffinity
  and ``<exclude>``, so this becomes the only foot-ball contact.

Pair params: sliding friction 0.3 and dampratio 0.14 are Table V. The time
constant, condim and solimp are not in the paper (ASSUMPTIONS.md).
"""

from __future__ import annotations

from typing import Callable

import mujoco

from joga.assets.ball import BALL_BODY_NAME, BALL_GEOM_NAME
from joga.assets.g1 import FOOT_BALL_HULLS, FOOT_BODIES

__all__ = ["FOOT_BALL_PAIR_NAMES", "foot_ball_contacts", "foot_ball_pair_names"]

FOOT_BALL_FRICTION = 0.3
FOOT_BALL_DAMPRATIO = 0.14
FOOT_BALL_TIMECONST = 0.02
"""MuJoCo's default solref time constant; not in Table V."""
FOOT_BALL_CONDIM = 3
"""Sliding friction only: Table V gives no torsional/rolling value for this pair."""

def foot_ball_pair_names(robot: str = "robot") -> tuple[str, ...]:
    """Pair names for entity ``robot``. The learner (``"robot"``) keeps the
    unprefixed names every single-robot task uses; any other entity's pairs
    carry its name, so two robots' pairs never collide."""
    prefix = "" if robot == "robot" else f"{robot}_"
    return tuple(f"{prefix}{h}_ball" for h in FOOT_BALL_HULLS)


FOOT_BALL_PAIR_NAMES = foot_ball_pair_names()


def foot_ball_contacts(
    robot: str = "robot", ball: str = BALL_BODY_NAME
) -> Callable[[mujoco.MjSpec], None]:
    """Scene ``spec_fn`` wiring the foot hulls of entity ``robot`` to ``ball``."""

    def apply(spec: mujoco.MjSpec) -> None:
        for body, hull, pair_name in zip(
            FOOT_BODIES, FOOT_BALL_HULLS, foot_ball_pair_names(robot), strict=True
        ):
            spec.add_exclude(
                bodyname1=f"{ball}/{BALL_BODY_NAME}", bodyname2=f"{robot}/{body}"
            )
            spec.add_pair(
                name=pair_name,
                geomname1=f"{robot}/{hull}",
                geomname2=f"{ball}/{BALL_GEOM_NAME}",
                condim=FOOT_BALL_CONDIM,
                friction=[FOOT_BALL_FRICTION, FOOT_BALL_FRICTION, 0.005, 0.0001, 0.0001],
                solref=[FOOT_BALL_TIMECONST, FOOT_BALL_DAMPRATIO],
            )

    return apply
