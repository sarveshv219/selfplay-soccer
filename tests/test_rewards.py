"""M2 reward unit tests: Table II formulas on hand-constructed states (CPU).

The reward functions only read entity state and the command, so a minimal
fake env stands in for the simulator and every value is checked against its
closed form. The robot is given a non-trivial yaw (and, where it matters, a
tilt) so frame mistakes show up.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz

from joga.core import mdp

YAW = 0.7
"""Robot heading for every case (rad)."""


def _env(*, ball_pos, ball_vel=(0.0, 0.0, 0.0), cmd=(0.0, 0.0), robot_pos=(1.0, -2.0, 0.8),
         roll=0.0, pitch=0.0, feet=None):
    t = lambda x: torch.tensor([x], dtype=torch.float32)  # noqa: E731
    quat = quat_from_euler_xyz(t(roll), t(pitch), t(YAW))
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=t(robot_pos), root_link_quat_w=quat,
        site_pos_w=torch.tensor([feet], dtype=torch.float32) if feet else None))
    ball = SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=t(ball_pos), root_link_lin_vel_w=t(ball_vel)))
    command = torch.tensor([[cmd[0], cmd[1], 0.0]])
    return SimpleNamespace(
        scene={"robot": robot, "ball": ball},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )


def _ahead(dist: float, lateral: float = 0.0, z: float = 0.11, robot=(1.0, -2.0)):
    """World position ``dist`` ahead / ``lateral`` left of the robot at YAW."""
    c, s = math.cos(YAW), math.sin(YAW)
    return (robot[0] + c * dist - s * lateral, robot[1] + s * dist + c * lateral, z)


def _val(x: torch.Tensor) -> float:
    return float(x.item())


# ---------------------------------------------------------------- ball_in_zone

def test_ball_in_zone_is_one_at_target_even_when_tilted():
    # Yaw frame: roll/pitch of the pelvis must not move the zone.
    env = _env(ball_pos=_ahead(0.2), roll=0.3, pitch=-0.2)
    assert _val(mdp.ball_in_zone(env)) == pytest.approx(1.0, abs=1e-6)


def test_ball_in_zone_closed_form_off_target():
    env = _env(ball_pos=_ahead(0.5, 0.3))
    want = math.exp(-((0.5 - 0.2) ** 2 + 0.3 ** 2))
    assert _val(mdp.ball_in_zone(env)) == pytest.approx(want, rel=1e-5)


def test_strike_zone_variant():
    env = _env(ball_pos=_ahead(0.3))
    want = math.exp(-6 * (0.3 - 0.1) ** 2)
    assert _val(mdp.ball_in_zone(env, target=(0.1, 0.0), sharpness=6.0)) == pytest.approx(want)


# -------------------------------------------------------------- ball_vel_match

def test_ball_vel_match_is_one_at_command():
    env = _env(ball_pos=_ahead(0.2), ball_vel=(0.8, -1.1, 0.4), cmd=(0.8, -1.1))
    assert _val(mdp.ball_vel_match(env, "c")) == pytest.approx(1.0)


def test_ball_vel_match_closed_form():
    env = _env(ball_pos=_ahead(0.2), ball_vel=(1.0, 0.0, 0.0), cmd=(0.0, 1.0))
    assert _val(mdp.ball_vel_match(env, "c")) == pytest.approx(math.exp(-2.0))


# ---------------------------------------------------------- ball_vel_along_cmd

@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
def test_i_near_boundary(speed):
    """I_near flips exactly at 0.4 + 0.25 ||v_cmd||."""
    radius = 0.4 + 0.25 * speed
    cmd = (speed, 0.0)
    vel = (1.0, 0.0, 0.0)
    inside = _env(ball_pos=_ahead(radius - 1e-3), ball_vel=vel, cmd=cmd)
    outside = _env(ball_pos=_ahead(radius + 1e-3), ball_vel=vel, cmd=cmd)
    assert _val(mdp.ball_vel_along_cmd(inside, "c")) == pytest.approx(1.0 / 2.5)
    assert _val(mdp.ball_vel_along_cmd(outside, "c")) == 0.0


def test_i_near_needs_command_above_point_one():
    env = _env(ball_pos=_ahead(0.2), ball_vel=(1.0, 0.0, 0.0), cmd=(0.09, 0.0))
    assert _val(mdp.ball_vel_along_cmd(env, "c")) == 0.0


def test_along_cmd_clips_at_zero_and_2p5():
    backwards = _env(ball_pos=_ahead(0.2), ball_vel=(-1.0, 0.0, 0.0), cmd=(1.0, 0.0))
    fast = _env(ball_pos=_ahead(0.2), ball_vel=(4.0, 0.0, 0.0), cmd=(1.0, 0.0))
    assert _val(mdp.ball_vel_along_cmd(backwards, "c")) == 0.0
    assert _val(mdp.ball_vel_along_cmd(fast, "c")) == pytest.approx(1.0)


def test_along_cmd_projects_on_command_direction():
    # Command along +y (world), ball moving at 1 m/s along +x and 1.5 along +y.
    env = _env(ball_pos=_ahead(0.2), ball_vel=(1.0, 1.5, 0.0), cmd=(0.0, 2.0))
    assert _val(mdp.ball_vel_along_cmd(env, "c")) == pytest.approx(1.5 / 2.5)


# ------------------------------------------------------------------- face_ball

@pytest.mark.parametrize("bearing, want", [
    (0.0, 1.0),
    (math.pi / 2, math.exp(-2.0)),
    (math.pi, math.exp(-4.0)),
])
def test_face_ball(bearing, want):
    d = 0.7
    env = _env(ball_pos=_ahead(d * math.cos(bearing), d * math.sin(bearing)))
    assert _val(mdp.face_ball(env)) == pytest.approx(want, rel=1e-5)


# -------------------------------------------------------------- feet_too_close

@pytest.mark.parametrize("gap, want", [
    (0.05, 1 - math.exp(-200 * 0.05 ** 2)),
    (0.10, 0.0),
    (0.20, 0.0),
    (0.00, 1 - math.exp(-200 * 0.1 ** 2)),
])
def test_feet_too_close(gap, want):
    env = _env(ball_pos=_ahead(0.2), feet=[[0.0, 0.0, 0.05], [0.0, gap, 0.3]])
    got = _val(mdp.feet_too_close(env, asset_cfg=SceneEntityCfg("robot")))
    assert got == pytest.approx(want, abs=1e-6)
