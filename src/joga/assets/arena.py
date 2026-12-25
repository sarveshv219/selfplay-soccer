"""1v1 pitch: open touchlines, painted markings and a goal at each end (PLAN.md §4 MS).

Added to the assembled scene's worldbody through ``SceneCfg.spec_fn``. Every env
is its own world, so with plane terrain and ``env_spacing = 0`` all env origins
are (0, 0, 0) and one pitch serves all envs.

Layout (world frame, metres): the pitch is x in [-L/2, L/2], y in [-W/2, W/2].
The learner (entity ``robot``) attacks the +x goal, the opponent the -x goal.
There are no walls: the ball is out once it is wholly over a line
(``joga.tasks.match.mdp.terminations``). The only things to hit are the two goals:
posts, a crossbar, and solid sides and back instead of a net.

The grass and the markings are drawn only (contype = conaffinity = 0).

All sizes are not from the paper: ASSUMPTIONS.md (A32, A39).
"""

from __future__ import annotations

import math

import mujoco

__all__ = [
    "FIELD_LENGTH", "FIELD_WIDTH", "GOAL_WIDTH", "GOAL_DEPTH", "GOAL_HEIGHT", "POST",
    "ARENA_GEOM_GROUP", "ARENA_GEOM_PREFIX", "MARKING_PREFIX", "goal_geoms", "marking_geoms",
    "add_arena",
]

FIELD_LENGTH = 12.0
FIELD_WIDTH = 6.0
GOAL_WIDTH = 1.5
"""Between the posts."""
GOAL_DEPTH = 0.5
GOAL_HEIGHT = 2.0
"""Under the crossbar."""
POST = 0.1
"""Thickness of the posts, the crossbar and the goal's sides and back."""
ARENA_GEOM_GROUP = 1
"""Not group 0, so the terrain-only foot height scan (include_geom_groups=(0,))
never hits a goal or a marking."""
ARENA_GEOM_PREFIX = "arena_"
MARKING_PREFIX = "marking_"

# Markings: looks only, in roughly the proportions of a full-size pitch.
_LINE = 0.06
_PENALTY_AREA = (1.9, 3.6)
_GOAL_AREA = (0.7, 2.3)
"""(depth, width) of the two boxes in front of each goal."""
_CIRCLE_RADIUS = 1.0
_CIRCLE_SEGMENTS = 40
_SURROUND = 1.5
"""Grass beyond the lines."""

_WHITE = (0.95, 0.95, 0.95, 1.0)
_GRASS = (0.20, 0.45, 0.20, 1.0)
_RGBA_NET = {+1: (0.9, 0.3, 0.2, 1.0), -1: (0.2, 0.4, 0.9, 1.0)}

Box = tuple[str, tuple[float, float, float], tuple[float, float, float],
            tuple[float, float, float, float]]
"""(name, centre, half-size, rgba)."""


def goal_geoms() -> list[Box]:
    """Every colliding box. Pure geometry, so tests can check it without a scene."""
    g, d, h, t = GOAL_WIDTH, GOAL_DEPTH, GOAL_HEIGHT, POST
    boxes = []
    for e, end in ((+1, "pos"), (-1, "neg")):
        line = e * FIELD_LENGTH / 2
        x_post, x_side = line + e * t / 2, line + e * (t + d) / 2
        for s, tag in ((+1, "left"), (-1, "right")):
            y = s * (g + t) / 2
            boxes.append((f"{ARENA_GEOM_PREFIX}post_{end}_{tag}", (x_post, y, (h + t) / 2),
                          (t / 2, t / 2, (h + t) / 2), _WHITE))
            boxes.append((f"{ARENA_GEOM_PREFIX}goal_{end}_{tag}", (x_side, y, h / 2),
                          ((d - t) / 2, t / 4, h / 2), _RGBA_NET[e]))
        boxes.append((f"{ARENA_GEOM_PREFIX}bar_{end}", (x_post, 0.0, h + t / 2),
                      (t / 2, g / 2, t / 2), _WHITE))
        boxes.append((f"{ARENA_GEOM_PREFIX}goal_{end}_back", (line + e * (d + t / 2), 0.0, h / 2),
                      (t / 2, g / 2 + t, h / 2), _RGBA_NET[e]))
    return boxes


def marking_geoms() -> list[tuple[Box, float]]:
    """(box, yaw) of the grass and every painted line. No collision."""
    L, W, w = FIELD_LENGTH, FIELD_WIDTH, _LINE / 2
    out: list[tuple[Box, float]] = []

    def add(name: str, x: float, y: float, hx: float, hy: float, yaw: float = 0.0,
            rgba=_WHITE, z: float = 0.002) -> None:
        out.append(((f"{MARKING_PREFIX}{name}", (x, y, z), (hx, hy, 0.0005), rgba), yaw))

    add("grass", 0, 0, L / 2 + _SURROUND, W / 2 + _SURROUND, rgba=_GRASS, z=0.0005)
    for s, tag in ((+1, "left"), (-1, "right")):
        add(f"touch_{tag}", 0, s * (W / 2 - w), L / 2, w)
    add("halfway", 0, 0, w, W / 2)
    add("spot", 0, 0, 0.08, 0.08)
    half_chord = _CIRCLE_RADIUS * math.tan(math.pi / _CIRCLE_SEGMENTS)
    for i in range(_CIRCLE_SEGMENTS):
        a = 2 * math.pi * i / _CIRCLE_SEGMENTS
        add(f"circle_{i}", _CIRCLE_RADIUS * math.cos(a), _CIRCLE_RADIUS * math.sin(a),
            w, half_chord, yaw=a)
    for e, end in ((+1, "pos"), (-1, "neg")):
        add(f"goal_line_{end}", e * (L / 2 - w), 0, w, W / 2)
        for box, (depth, width) in (("penalty", _PENALTY_AREA), ("goal", _GOAL_AREA)):
            add(f"{box}_{end}_front", e * (L / 2 - depth), 0, w, width / 2)
            for s, tag in ((+1, "left"), (-1, "right")):
                add(f"{box}_{end}_{tag}", e * (L / 2 - depth / 2), s * (width / 2 - w),
                    depth / 2, w)
    return out


def add_arena(spec: mujoco.MjSpec) -> None:
    """Add the goals (they collide with both robots and the ball) and the markings
    (drawn only) to ``spec.worldbody``."""
    for name, pos, half, rgba in goal_geoms():
        spec.worldbody.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half),
            rgba=list(rgba), contype=1, conaffinity=1, group=ARENA_GEOM_GROUP)
    for (name, pos, half, rgba), yaw in marking_geoms():
        spec.worldbody.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(half),
            quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
            rgba=list(rgba), contype=0, conaffinity=0, group=ARENA_GEOM_GROUP)
