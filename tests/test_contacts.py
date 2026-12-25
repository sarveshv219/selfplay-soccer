"""M1b — foot-ball contact wiring on the compiled Joga-Dribble scene (CPU).

Static checks on the model, then a randomized collision check: random joint
configurations with the ball dropped around a foot, contacts from
``mj_forward``. The sole capsules must never produce a ball contact, and the
check is only meaningful if they often *overlap* the ball geometrically, so
that count is asserted too (positive control).
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg

from joga.assets import BALL_GEOM_NAME, FOOT_BALL_HULLS, FOOT_BODIES
from joga.assets.contacts import FOOT_BALL_DAMPRATIO, FOOT_BALL_FRICTION

TRIALS = 1000
BALL_OFFSET = 0.15
"""Ball centre is sampled uniformly in a cube of this half-width (m) around a
foot body's origin: ball radius 0.11 plus the foot's ~0.13 m half-length
puts most samples in or near contact."""
MIN_SOLE_OVERLAPS = 100


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    cfg = load_env_cfg("Joga-Dribble")
    cfg.scene.num_envs = 1
    return Scene(cfg.scene, device="cpu").compile()


def _gid(m, name: str) -> int:
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert i >= 0, name
    return i


def _soles(m) -> list[int]:
    return [_gid(m, f"robot/{s}_foot{i}_collision")
            for s in ("left", "right") for i in range(1, 8)]


def test_ball_has_strictly_highest_priority(model):
    ball = _gid(model, f"ball/{BALL_GEOM_NAME}")
    others = np.delete(model.geom_priority, ball)
    assert model.geom_priority[ball] > others.max()


def test_hulls_collide_only_through_pairs(model):
    for hull in FOOT_BALL_HULLS:
        g = _gid(model, f"robot/{hull}")
        assert model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        assert model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0


def test_exactly_two_foot_ball_pairs(model):
    ball = _gid(model, f"ball/{BALL_GEOM_NAME}")
    hulls = {_gid(model, f"robot/{h}") for h in FOOT_BALL_HULLS}
    assert model.npair == 2
    for p in range(model.npair):
        assert {model.pair_geom1[p], model.pair_geom2[p]} in ({h, ball} for h in hulls)
        assert model.pair_friction[p, 0] == pytest.approx(FOOT_BALL_FRICTION)
        assert model.pair_solref[p, 1] == pytest.approx(FOOT_BALL_DAMPRATIO)
    assert {model.pair_geom1[p] for p in range(2)} | {model.pair_geom2[p] for p in range(2)} \
        == hulls | {ball}


def test_soles_never_touch_ball_but_hulls_do(model):
    m, d = model, mujoco.MjData(model)
    rng = np.random.default_rng(0)
    ball_geom = _gid(m, f"ball/{BALL_GEOM_NAME}")
    ball_body = m.geom_bodyid[ball_geom]
    ball_qadr = m.jnt_qposadr[m.body_jntadr[ball_body]]
    soles, hulls = set(_soles(m)), {_gid(m, f"robot/{h}") for h in FOOT_BALL_HULLS}
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    foot_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"robot/{b}")
                   for b in FOOT_BODIES]
    fromto = np.zeros(6)

    sole_contacts = hull_contacts = sole_overlaps = 0
    for _ in range(TRIALS):
        mujoco.mj_resetData(m, d)
        for j in hinges:
            lo, hi = m.jnt_range[j]
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, d)
        foot = foot_bodies[rng.integers(2)]
        d.qpos[ball_qadr:ball_qadr + 3] = d.xpos[foot] + rng.uniform(-BALL_OFFSET, BALL_OFFSET, 3)
        mujoco.mj_forward(m, d)

        pairs = np.asarray(d.contact.geom)[: d.ncon]
        with_ball = pairs[(pairs == ball_geom).any(axis=1)]
        other = with_ball[with_ball != ball_geom]
        sole_contacts += int(np.isin(other, list(soles)).any())
        hull_contacts += int(np.isin(other, list(hulls)).any())
        sole_overlaps += int(any(
            mujoco.mj_geomDistance(m, d, s, ball_geom, 0.0, fromto) < 0 for s in soles))

    print(f"\n{TRIALS} trials: sole-ball geometric overlaps {sole_overlaps}, "
          f"sole-ball contacts {sole_contacts}, hull-ball contacts {hull_contacts}")
    assert sole_overlaps >= MIN_SOLE_OVERLAPS, "positive control: placement too sparse"
    assert sole_contacts == 0
    assert hull_contacts > 0
