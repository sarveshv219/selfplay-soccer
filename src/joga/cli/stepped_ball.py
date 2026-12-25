"""joga-stepped-ball — M1c: does a stepped-on ball roll out from under the foot?

Scene: the training ball scene plus one G1 foot hull (the
``left_ankle_roll_link`` mesh, convex hull) wired to the ball with the same
explicit ``<pair>`` params as ``joga.assets.contacts``. The hull has no
dynamic collisions, so the ball is its only contact.

The foot rides a vertical slide joint with a fixed orientation, mass
``FOOT_MASS``, and is pushed down by the whole G1 weight (robot mass x g),
i.e. single-support stance landing on the ball. It starts with its lowest
point 1 cm above the ball's top.

Grid: tilt of the foot about a random horizontal axis x horizontal offset of
the foot's footprint centre from the ball centre (random direction), random
yaw, ``--trials`` per cell. A trial **escapes** at the first step where the
ball centre's xy lies outside the footprint (ground projection of the
hull's vertices, convex). Pass (PLAN.md M1c): every trial with a tilt of at
least ``MIN_TILT_DEG`` escapes within ``ESCAPE_S``.

A perfectly flat sole is reported but not gated: a plane pressing on a sphere
pushes along the plane normal, i.e. straight down, so nothing drives the ball
sideways whatever the friction. Measured 2026-10-27: 0 deg pins the ball in
most trials on both engines, 1 deg already frees it in every trial
(notes/M1.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import tyro

from joga.cli._engines import build_ball_scene, make_engine

__all__ = ["main"]

ESCAPE_S = 0.5
MIN_TILT_DEG = 1.0
MAX_SIM_S = 1.0
START_GAP = 0.01
FOOT_MASS = 1.0
"""Moving mass of the foot (kg). The real ankle-roll link is 0.61 kg, but the
foot is driven by the leg; with the weight force applied, this only sets how
fast the foot reaches the ball."""
FOOT_MESH = "left_ankle_roll_link"


@dataclass
class Cfg:
    engine: tuple[str, ...] = ("mujoco", "warp")
    tilts_deg: tuple[float, ...] = (0.0, 1.0, 2.0, 5.0, 10.0)
    offsets_cm: tuple[float, ...] = (0.0, 1.0, 2.0)
    trials: int = 8
    seed: int = 0


def _robot_weight() -> float:
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    m = get_spec().compile()
    return float(m.body_mass.sum() * 9.81)


def _add_foot(spec: mujoco.MjSpec) -> None:
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML, get_spec

    from joga.assets.contacts import (
        FOOT_BALL_CONDIM,
        FOOT_BALL_DAMPRATIO,
        FOOT_BALL_FRICTION,
        FOOT_BALL_TIMECONST,
    )

    mesh_file = G1_XML.parent / get_spec().meshdir / f"{FOOT_MESH}.STL"
    spec.add_mesh(name="foot_mesh", file=str(mesh_file))
    carrier = spec.worldbody.add_body(name="foot_carrier")
    carrier.add_joint(name="foot_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    carrier.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01],
                     contype=0, conaffinity=0, mass=FOOT_MASS)
    foot = carrier.add_body(name="foot")
    foot.add_geom(name="foot_hull", type=mujoco.mjtGeom.mjGEOM_MESH,
                  meshname="foot_mesh", contype=0, conaffinity=0, density=0.0)
    spec.add_pair(
        geomname1="foot_hull", geomname2="ball/ball_collision",
        condim=FOOT_BALL_CONDIM,
        friction=[FOOT_BALL_FRICTION, FOOT_BALL_FRICTION, 0.005, 0.0001, 0.0001],
        solref=[FOOT_BALL_TIMECONST, FOOT_BALL_DAMPRATIO],
    )


def _hull_2d(points: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of 2-D points, monotone chain."""
    pts = sorted(map(tuple, points))

    def half(seq):
        out: list[tuple[float, float]] = []
        for p in seq:
            while len(out) >= 2 and np.cross(np.subtract(out[-1], out[-2]),
                                             np.subtract(p, out[-2])) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(reversed(pts))
    return np.array(lower[:-1] + upper[:-1])


def _inside(poly: np.ndarray, p: np.ndarray) -> bool:
    edges = np.roll(poly, -1, axis=0) - poly
    return bool(np.all(edges[:, 0] * (p[1] - poly[:, 1]) - edges[:, 1] * (p[0] - poly[:, 0]) >= 0))


def _rot(axis_angle: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, axis_angle / (np.linalg.norm(axis_angle) or 1.0),
                              float(np.linalg.norm(axis_angle)))
    return quat


def run_trial(engine: str, model, weight: float, tilt_deg: float, offset_m: float,
              rng: np.random.Generator) -> float:
    """Seconds until the ball leaves the footprint, or nan if it never does."""
    from joga.assets.ball import BALL_RADIUS as r

    hull = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "foot_hull")
    foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot")
    carrier = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "foot_carrier")
    mesh = model.geom_dataid[hull]
    verts = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]

    # Orientation: random yaw, then tilt about a random horizontal axis.
    yaw = _rot(np.array([0, 0, rng.uniform(-math.pi, math.pi)]))
    phi = rng.uniform(-math.pi, math.pi)
    tilt = _rot(math.radians(tilt_deg) * np.array([math.cos(phi), math.sin(phi), 0.0]))
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, tilt, yaw)
    model.body_quat[foot] = q

    # Hull vertices in the carrier frame for this orientation.
    d0 = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d0)
    v_world0 = d0.geom_xpos[hull] + verts @ d0.geom_xmat[hull].reshape(3, 3).T
    footprint0 = _hull_2d(v_world0[:, :2])
    centre = footprint0.mean(axis=0)  # mean of the footprint polygon's corners
    direction = rng.uniform(-math.pi, math.pi)
    target = offset_m * np.array([math.cos(direction), math.sin(direction)])
    model.body_pos[carrier] = [
        target[0] - centre[0] + d0.xpos[carrier][0],
        target[1] - centre[1] + d0.xpos[carrier][1],
        2 * r + START_GAP - v_world0[:, 2].min() + d0.xpos[carrier][2],
    ]

    qpos = np.zeros(model.nq)
    qpos[0:3] = (0, 0, r)
    qpos[3] = 1.0
    xfrc = np.zeros((model.nbody, 6))
    xfrc[carrier, 2] = -weight
    e = make_engine(engine, model, qpos, np.zeros(model.nv), xfrc)

    # The foot only slides along world z with a fixed orientation, so its
    # footprint is fixed for the trial: the initial one, moved to the target.
    footprint = footprint0 + (target - centre)
    dt = model.opt.timestep
    for k in range(int(MAX_SIM_S / dt)):
        e.step()
        if not _inside(footprint, e.pos[:2]):
            return (k + 1) * dt
    return math.nan


def main() -> None:
    cfg = tyro.cli(Cfg)
    weight = _robot_weight()
    print(f"foot pressed by G1 weight {weight:.1f} N; escape = ball centre leaves the "
          f"footprint; pass = every trial within {ESCAPE_S} s; {cfg.trials} trials/cell")
    failed = 0
    for engine in cfg.engine:
        model = build_ball_scene(_add_foot)
        rng = np.random.default_rng(cfg.seed)
        for tilt in cfg.tilts_deg:
            for off in cfg.offsets_cm:
                t = np.array([run_trial(engine, model, weight, tilt, off / 100, rng)
                              for _ in range(cfg.trials)])
                ok = np.isfinite(t) & (t <= ESCAPE_S)
                gated = tilt >= MIN_TILT_DEG
                failed += int((~ok).sum()) if gated else 0
                worst = "never" if np.isnan(t).any() else f"{np.nanmax(t):.3f}s"
                print(f"  {engine:6s} tilt {tilt:4.1f} deg  offset {off:3.1f} cm  "
                      f"escaped {ok.sum()}/{cfg.trials}  worst {worst}"
                      f"{'' if gated else '  (flat sole: information only)'}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
