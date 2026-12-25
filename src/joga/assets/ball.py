"""FIFA size-5 ball entity — a hollow free-flying sphere (Joga Table V).

A primitive, not a mesh: a ball is fully specified by radius, mass and contact
params, so generating the spec is exact (pattern from orcs ``assets/ball.py``).

*Ball takes contact priority.* With unequal ``priority`` MuJoCo uses the
higher-priority geom's friction / solref / solimp without mixing, so every
ball contact (ground, robot) uses the params below, and ball contact DR
randomizes this geom's fields. G1's sole capsules are priority 1 and every
other geom 0 (mjlab ``g1_constants.py``), hence ``BALL_PRIORITY = 2``.
The explicit foot-hull <pair>s (M1) override this per pair.
"""

from __future__ import annotations

from typing import Callable

import mujoco
from mjlab.entity import EntityCfg

__all__ = [
    "BALL_BODY_NAME", "BALL_GEOM_NAME", "BALL_RADIUS", "BALL_MASS",
    "BALL_PRIORITY", "ball_entity_cfg",
]

BALL_BODY_NAME = "ball"
BALL_GEOM_NAME = "ball_collision"

BALL_RADIUS = 0.11
BALL_MASS = 0.43
BALL_PRIORITY = 2

# Table V nominal ball-ground contact. friction = (slide, torsional, rolling);
# solref = (timeconst s, dampratio); solimp = (dmin, dmax, then MuJoCo's
# default width 0.001 / midpoint 0.5 / power 2 — the paper gives two values).
BALL_FRICTION = (0.75, 0.05, 0.02)
BALL_SOLREF = (0.055, 0.18)
BALL_SOLIMP = (0.85, 0.95, 0.001, 0.5, 2.0)

_XML = """
<mujoco model="ball">
  <asset>
    <material name="ball_mat" rgba="0.95 0.95 0.95 1" specular="0.3" shininess="0.4"/>
  </asset>
  <worldbody>
    <body name="{body}">
      <freejoint/>
      <geom name="{geom}" type="sphere" size="{radius}" mass="{mass}"
            shellinertia="true" condim="6" priority="{priority}"
            friction="{friction}" solref="{solref}" solimp="{solimp}"
            material="ball_mat"/>
    </body>
  </worldbody>
</mujoco>
"""


def _fmt(values: tuple[float, ...]) -> str:
    return " ".join(str(v) for v in values)


def _spec_fn(xml: str) -> Callable[[], mujoco.MjSpec]:
    return lambda: mujoco.MjSpec.from_string(xml)


def ball_entity_cfg(
    init_pos: tuple[float, float, float] = (0.7, 0.0, BALL_RADIUS),
) -> EntityCfg:
    """One hollow sphere with a freejoint. ``shellinertia`` gives I = (2/3)mr²
    (thin shell), condim 6 enables torsional and rolling friction."""
    xml = _XML.format(
        body=BALL_BODY_NAME, geom=BALL_GEOM_NAME, radius=BALL_RADIUS,
        mass=BALL_MASS, priority=BALL_PRIORITY, friction=_fmt(BALL_FRICTION),
        solref=_fmt(BALL_SOLREF), solimp=_fmt(BALL_SOLIMP),
    )
    return EntityCfg(
        spec_fn=_spec_fn(xml),
        init_state=EntityCfg.InitialStateCfg(pos=init_pos),
    )
