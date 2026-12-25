"""Joga's G1: mjlab's 29-DoF G1 plus one ball-contact hull per foot.

The G1 MJCF collides with the ground through 7 sole capsules per foot. Joga
adds a second collider per foot for the BALL only: a geom on each
``*_ankle_roll_link`` using that link's own mesh, which MuJoCo collides as its
convex hull. The hull has ``contype = conaffinity = 0``, so it never collides
dynamically. It touches the ball only through the explicit ``<pair>`` that
``joga.assets.contacts`` adds at scene level, and the sole capsules are
excluded from the ball there too, so the two colliders never double-count.

The hull's name deliberately does not match mjlab's ``.*_collision``
CollisionCfg pattern, which would otherwise set its contype back to 1.
"""

from __future__ import annotations

import mujoco
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
    ACTUATOR_4010,
    ACTUATOR_5020,
    ACTUATOR_7520_14,
    ACTUATOR_7520_22,
    G1_ACTUATOR_4010,
    G1_ACTUATOR_5020,
    G1_ACTUATOR_7520_14,
    G1_ACTUATOR_7520_22,
    G1_ACTUATOR_ANKLE,
    G1_ACTUATOR_WAIST,
    get_g1_robot_cfg,
    get_spec,
)
from mjlab.entity import EntityCfg

__all__ = [
    "FOOT_BODIES", "FOOT_BALL_HULLS", "FOOT_SITES", "G1_NO_LOAD_SPEED", "TORSO_ANG_VEL_SENSOR",
    "TORSO_UPVECTOR_SENSOR", "joga_g1_robot_cfg",
]

SIDES = ("left", "right")
FOOT_BODIES = tuple(f"{s}_ankle_roll_link" for s in SIDES)
FOOT_BALL_HULLS = tuple(f"{s}_foot_ball_hull" for s in SIDES)
FOOT_SITES = tuple(f"{s}_foot" for s in SIDES)

TORSO_ANG_VEL_SENSOR = "imu_torso_ang_vel"
TORSO_UPVECTOR_SENSOR = "imu_torso_upvector"
"""Torso IMU sensors on the MJCF's existing ``imu_in_torso`` site. The paper's
actor reads *torso* angular velocity; mjlab's G1 sensors sit on the pelvis.
Scene names are prefixed by the entity: ``robot/imu_torso_ang_vel``."""

G1_NO_LOAD_SPEED: dict[str, float] = {
    pattern: motor.velocity_limit
    for group, motor in (
        (G1_ACTUATOR_5020, ACTUATOR_5020),
        (G1_ACTUATOR_7520_14, ACTUATOR_7520_14),
        (G1_ACTUATOR_7520_22, ACTUATOR_7520_22),
        (G1_ACTUATOR_4010, ACTUATOR_4010),
        # Waist pitch/roll and ankles: two 5020s in parallel through a 1:1
        # linkage (mjlab's assumption) -> twice the torque, the same speed.
        (G1_ACTUATOR_WAIST, ACTUATOR_5020),
        (G1_ACTUATOR_ANKLE, ACTUATOR_5020),
    )
    for pattern in group.target_names_expr
}
"""Joint regex -> no-load speed (rad/s) for torque-speed clipping, from
mjlab's ``ElectricActuator`` constants. Stall torque is the actuator's
forcerange (``effort_limit``), read from the model. ASSUMPTIONS.md."""

HULL_GROUP = 3
"""MuJoCo geom group, hidden by default in the viewer like other colliders."""


def _joga_g1_spec() -> mujoco.MjSpec:
    spec = get_spec()
    for body_name, hull_name in zip(FOOT_BODIES, FOOT_BALL_HULLS, strict=True):
        spec.body(body_name).add_geom(
            name=hull_name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=body_name,  # the G1 MJCF names each link mesh after its body
            contype=0,
            conaffinity=0,
            group=HULL_GROUP,
            density=0.0,  # the body's <inertial> is authoritative; keep it so
            rgba=[0.2, 0.6, 1.0, 0.3],
        )
    # Same pattern as the MJCF's pelvis imu_ang_vel / imu_upvector.
    spec.add_sensor(name=TORSO_ANG_VEL_SENSOR, type=mujoco.mjtSensor.mjSENS_GYRO,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_in_torso")
    spec.add_sensor(name=TORSO_UPVECTOR_SENSOR, type=mujoco.mjtSensor.mjSENS_FRAMEZAXIS,
                    objtype=mujoco.mjtObj.mjOBJ_BODY, objname="world",
                    reftype=mujoco.mjtObj.mjOBJ_SITE, refname="imu_in_torso")
    return spec


def joga_g1_robot_cfg() -> EntityCfg:
    """mjlab's G1 cfg (actuators, keyframe, collisions) with the hull spec."""
    cfg = get_g1_robot_cfg()
    cfg.spec_fn = _joga_g1_spec
    return cfg
