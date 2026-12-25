"""joga-fifa-ball-tests — M1a: the FIFA turf tests on the simulated ball.

Ball alone on mjlab's ground plane, solver options taken from the training cfg
(``Joga-Dribble``: 5 ms, implicitfast, Newton), nominal Table V params.
One run per test and engine:

  drop    released from rest with its bottom at 2 m; apex of the first
          rebound, as ball-bottom height.                    pass 0.60-1.00 m
  roll    released at rest on a 1 m high ramp; distance from the ramp's foot
          to where ball speed first drops below 1 cm/s.      pass 4-10 m
  impact  launched at 13.89 m/s (50 km/h), 28 deg below horizontal, from just
          above the ground; |v_out| / |v_in| of the linear velocity over the
          first contact.                                     pass 0.45-0.70

Engines: ``mujoco`` (CPU reference) and ``warp`` (mujoco-warp, the training
engine; answers PLAN R2 for condim-6 rolling friction).

The ramp's incline and transition are not in the paper (ASSUMPTIONS.md): a
straight slope at ``--ramp-deg`` joined to the floor by a circular arc of
radius ``--ramp-arc-radius``, built from thin boxes, so the ball is not
knocked by a corner at the foot. ``--sweep-ramp`` also reports 30 and 60 deg.

``--corners`` (information only; the paper claims nominal passes) reruns all
three tests on the CPU engine at every corner of the Table V ball-ground DR
box: 2^7 = 128 combinations of (sliding, torsional, rolling friction,
solref timeconst, dampratio, solimp dmin, dmax).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import mujoco
import numpy as np
import tyro

from joga.cli._engines import build_ball_scene, make_engine

__all__ = ["main"]

DROP_HEIGHT = 2.0
RAMP_HEIGHT = 1.0
IMPACT_SPEED = 50 / 3.6
IMPACT_ANGLE_DEG = 28.0
IMPACT_START_GAP = 0.02
"""Ball-bottom height (m) at launch: close enough that gravity barely changes
the impact velocity, far enough that the first step is contact-free."""
STOP_SPEED = 0.01
MAX_SIM_S = 60.0

PASS = {"drop": (0.60, 1.00), "roll": (4.0, 10.0), "impact": (0.45, 0.70)}

# Table V ball-ground DR box (the joga prompt's table, verbatim).
DR_BOX = {
    "slide": (0.5, 0.9),
    "torsion": (0.01, 0.6),
    "roll": (0.014, 0.028),
    "timeconst": (0.05, 0.06),
    "dampratio": (0.14, 0.20),
    "dmin": (0.8, 0.9),
    "dmax": (0.9, 0.98),
}

RAMP_SEGMENTS = 16
RAMP_THICKNESS = 0.05
RAMP_WIDTH = 0.5


@dataclass
class Cfg:
    engine: tuple[str, ...] = ("mujoco", "warp")
    ramp_deg: float = 45.0
    ramp_arc_radius: float = 0.5
    sweep_ramp: bool = False
    corners: bool = False


# ---------------------------------------------------------------------------
# Model (scene + engines: joga.cli._engines)
# ---------------------------------------------------------------------------

def _ramp_profile(deg: float, arc_r: float) -> list[tuple[float, float]]:
    """(x, z) polyline of the ramp surface, high end first, foot at (0, 0)."""
    th = math.radians(deg)
    arc = [(-arc_r * math.sin(p), arc_r * (1 - math.cos(p)))
           for p in np.linspace(th, 0.0, RAMP_SEGMENTS + 1)]
    x0, z0 = arc[0]
    run = (RAMP_HEIGHT - z0) / math.tan(th)
    return [(x0 - run, RAMP_HEIGHT), *arc]


def _add_ramp(spec: mujoco.MjSpec, profile: list[tuple[float, float]]) -> None:
    for i, ((xa, za), (xb, zb)) in enumerate(itertools.pairwise(profile)):
        length = math.hypot(xb - xa, zb - za)
        ux, uz = (xb - xa) / length, (zb - za) / length
        nx, nz = -uz, ux  # upward surface normal
        beta = math.atan2(-uz, ux)  # rotation about +y taking +x onto u
        spec.worldbody.add_geom(
            name=f"ramp_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[length / 2, RAMP_WIDTH, RAMP_THICKNESS],
            pos=[(xa + xb) / 2 - RAMP_THICKNESS * nx, 0.0,
                 (za + zb) / 2 - RAMP_THICKNESS * nz],
            quat=[math.cos(beta / 2), 0.0, math.sin(beta / 2), 0.0],
        )


def build_model(profile: list[tuple[float, float]] | None = None) -> mujoco.MjModel:
    """Ground plane + ball (training solver options), optional ramp."""
    return build_ball_scene(None if profile is None else lambda spec: _add_ramp(spec, profile))


def _max_steps(model) -> int:
    return int(MAX_SIM_S / model.opt.timestep)


def _state(model, pos, lin_vel) -> tuple[np.ndarray, np.ndarray]:
    qpos = np.zeros(model.nq)
    qpos[0:3] = pos
    qpos[3] = 1.0
    qvel = np.zeros(model.nv)
    qvel[0:3] = lin_vel
    return qpos, qvel


# ---------------------------------------------------------------------------
# Tests — each returns the measured value (nan if the event never happened)
# ---------------------------------------------------------------------------

def drop_test(engine: str, model, r: float) -> float:
    e = make_engine(engine, model, *_state(model, (0, 0, DROP_HEIGHT + r), (0, 0, 0)))
    phase, apex = "falling", -math.inf
    for _ in range(_max_steps(model)):
        e.step()
        if phase == "falling" and e.in_contact():
            phase = "contact"
        elif phase == "contact" and not e.in_contact():
            phase = "rising"
        if phase == "rising":
            apex = max(apex, e.pos[2] - r)
            if e.vel[2] < 0:
                return apex
    return math.nan


def roll_test(engine: str, model, r: float, profile) -> float:
    (xa, za), (xb, zb) = profile[0], profile[1]
    length = math.hypot(xb - xa, zb - za)
    nx, nz = -(zb - za) / length, (xb - xa) / length
    start = (xa + 0.02 * (xb - xa) / length + r * nx, 0.0,
             za + 0.02 * (zb - za) / length + r * nz)
    e = make_engine(engine, model, *_state(model, start, (0, 0, 0)))
    for _ in range(_max_steps(model)):
        e.step()
        if e.pos[0] > 0 and np.linalg.norm(e.vel) < STOP_SPEED:
            return float(e.pos[0])
    return math.nan


def impact_test(engine: str, model, r: float) -> float:
    a = math.radians(IMPACT_ANGLE_DEG)
    v0 = (IMPACT_SPEED * math.cos(a), 0.0, -IMPACT_SPEED * math.sin(a))
    e = make_engine(engine, model, *_state(model, (0, 0, r + IMPACT_START_GAP), v0))
    v_in = None
    for _ in range(_max_steps(model)):
        before = e.vel
        e.step()
        if v_in is None and e.in_contact():
            v_in = np.linalg.norm(before)
        elif v_in is not None and not e.in_contact():
            return float(np.linalg.norm(e.vel) / v_in)
    return math.nan


# ---------------------------------------------------------------------------

def _set_ball_params(model, p: dict[str, float]) -> None:
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball/ball_collision")
    model.geom_friction[g] = (p["slide"], p["torsion"], p["roll"])
    model.geom_solref[g] = (p["timeconst"], p["dampratio"])
    model.geom_solimp[g, 0:2] = (p["dmin"], p["dmax"])


def run_all(engine: str, flat, ramp, profile, r) -> dict[str, float]:
    return {
        "drop": drop_test(engine, flat, r),
        "roll": roll_test(engine, ramp, r, profile),
        "impact": impact_test(engine, flat, r),
    }


def _verdict(name: str, value: float) -> str:
    lo, hi = PASS[name]
    return "PASS" if lo <= value <= hi else "FAIL"


def main() -> None:
    cfg = tyro.cli(Cfg)
    from joga.assets.ball import BALL_RADIUS as r

    profile = _ramp_profile(cfg.ramp_deg, cfg.ramp_arc_radius)
    flat, ramp = build_model(), build_model(profile)
    print(f"dt={flat.opt.timestep}s integrator={mujoco.mjtIntegrator(flat.opt.integrator).name} "
          f"solver={mujoco.mjtSolver(flat.opt.solver).name} cone={mujoco.mjtCone(flat.opt.cone).name}; "
          f"ramp {RAMP_HEIGHT} m at {cfg.ramp_deg} deg, arc radius {cfg.ramp_arc_radius} m")
    failed = 0
    for engine in cfg.engine:
        res = run_all(engine, flat, ramp, profile, r)
        for name, value in res.items():
            v = _verdict(name, value)
            failed += v == "FAIL"
            lo, hi = PASS[name]
            print(f"  {engine:6s} {name:6s} {value:8.3f}  [{lo}, {hi}]  {v}")

    if cfg.sweep_ramp:
        print("ramp-angle sensitivity (information only, mujoco engine):")
        for deg in (30.0, 45.0, 60.0):
            prof = _ramp_profile(deg, cfg.ramp_arc_radius)
            print(f"  {deg:4.0f} deg  roll {roll_test('mujoco', build_model(prof), r, prof):6.3f} m")

    if cfg.corners:
        keys = list(DR_BOX)
        fails = {k: 0 for k in PASS}
        lines = []
        for combo in itertools.product((0, 1), repeat=len(keys)):
            p = {k: DR_BOX[k][b] for k, b in zip(keys, combo, strict=True)}
            _set_ball_params(flat, p)
            _set_ball_params(ramp, p)
            res = run_all("mujoco", flat, ramp, profile, r)
            bad = [k for k, v in res.items() if _verdict(k, v) == "FAIL"]
            for k in bad:
                fails[k] += 1
            if bad:
                lines.append(f"  {''.join('HL'[1 - b] for b in combo)}  "
                             + "  ".join(f"{k}={res[k]:.3f}" for k in PASS) + f"  fail: {bad}")
        n = 2 ** len(keys)
        print(f"DR corners (information only, mujoco engine), key order {keys}, H=high L=low:")
        print(f"  failing corners per test out of {n}: {fails}")
        print("\n".join(lines))

    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
