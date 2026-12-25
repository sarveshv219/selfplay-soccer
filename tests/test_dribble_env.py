"""M2 env-level checks on the real Joga-Dribble env (GPU; skipped without CUDA).

One 256-env build:
- reset places the ball 0.4-1.0 m straight ahead of the robot, at rest;
- command sampling: speeds in range, ~10% standing, directions cover 360 deg;
- the resampling-interval curriculum switches at 10k / 14k / 18k iterations;
- Table V contact DR lands inside its ranges and differs across worlds;
- the ball rests on both terrain tiles (sphere-hfield on mujoco-warp, R2).
"""

from __future__ import annotations

import math

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from joga.assets.ball import BALL_RADIUS
from joga.core.domain import BALL_GROUND, FOOT_BALL_DAMPRATIO, FOOT_GROUND
from joga.tasks.dribble import env_cfg as dribble

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

N = 256


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg("Joga-Dribble")
    cfg.scene.num_envs = N
    e = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    e.reset()
    yield e
    e.close()


def test_ball_reset_ahead_at_rest(env):
    robot, ball = env.scene["robot"], env.scene["ball"]
    rel = ball.data.root_link_pos_w - robot.data.root_link_pos_w
    rel_yaw = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), rel)
    lo, hi = dribble.BALL_AHEAD_RANGE
    assert torch.all(rel_yaw[:, 0] >= lo - 1e-4) and torch.all(rel_yaw[:, 0] <= hi + 1e-4)
    assert torch.all(rel_yaw[:, 1].abs() < 1e-4)
    assert torch.all(ball.data.root_link_lin_vel_w.abs() < 1e-5)


def test_command_sampling(env):
    term = env.command_manager.get_term(dribble.COMMAND)
    ids = torch.arange(N, device=env.device)
    speeds, angles = [], []
    for _ in range(40):  # 40 x 256 = 10,240 resamples
        term._resample_command(ids)
        v = term.command[:, :2]
        speeds.append(torch.norm(v, dim=1))
        angles.append(torch.atan2(v[:, 1], v[:, 0]))
    speed, angle = torch.cat(speeds), torch.cat(angles)
    standing = (speed == 0).float().mean().item()
    assert abs(standing - dribble.STANDING_FRACTION) < 0.02, standing
    assert speed.max() <= dribble.SPEED_RANGE[1] + 1e-6
    moving = angle[speed > 0]
    hist = torch.histc(moving, bins=8, min=-math.pi, max=math.pi) / moving.numel()
    assert torch.all((hist - 1 / 8).abs() < 0.02), hist
    assert torch.all(term.command[:, 2] == 0)


def test_resample_curriculum_stages(env):
    term_cfg = env.command_manager.get_term(dribble.COMMAND).cfg
    spi = 24
    saved = env.common_step_counter
    try:
        for it, want in [(0, (7.0, 7.0)), (9_999, (7.0, 7.0)), (10_000, (5.0, 7.0)),
                         (14_000, (3.0, 7.0)), (18_000, (2.0, 8.0)), (30_000, (2.0, 8.0))]:
            env.common_step_counter = it * spi
            env.curriculum_manager.compute()
            assert tuple(term_cfg.resampling_time_range) == want, it
    finally:
        env.common_step_counter = saved
        env.curriculum_manager.compute()


def _in(x: torch.Tensor, rng: tuple[float, float]) -> bool:
    return bool(torch.all(x >= rng[0] - 1e-6) and torch.all(x <= rng[1] + 1e-6))


def test_contact_dr_ranges_and_per_world(env):
    import mujoco

    m, mm = env.sim.model, env.sim.mj_model
    gid = lambda n: mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
    ball, sole = gid("ball/ball_collision"), gid("robot/left_foot4_collision")
    for axis, rng in BALL_GROUND["friction"].items():
        assert _in(m.geom_friction[:, ball, axis], rng)
    for axis, rng in BALL_GROUND["solref"].items():
        assert _in(m.geom_solref[:, ball, axis], rng)
    for axis, rng in BALL_GROUND["solimp"].items():
        assert _in(m.geom_solimp[:, ball, axis], rng)
    assert _in(m.geom_friction[:, sole, 0], FOOT_GROUND["friction"])
    for axis, rng in FOOT_GROUND["solref"].items():
        assert _in(m.geom_solref[:, sole, axis], rng)
    pairs = [mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_PAIR, f"{s}_foot_ball_hull_ball")
             for s in ("left", "right")]
    assert _in(m.pair_solref[:, pairs, 1], FOOT_BALL_DAMPRATIO)
    # Per world, not one shared draw.
    assert m.geom_friction[:, ball, 0].std() > 0.05
    assert m.geom_friction[:, sole, 0].std() > 0.1


def test_ball_rests_on_both_tiles(env):
    """Zero actions for 1 s; the ball must sit on the ground on the flat and
    the 0-1 cm noise tile alike (no fall-through, no float)."""
    env.reset()
    act = torch.zeros((N, env.single_action_space.shape[0]), device=env.device)
    for _ in range(50):
        env.step(act)
    z = env.scene["ball"].data.root_link_pos_w[:, 2]
    tile = env.scene.terrain.terrain_types
    # Envs reset during the 50 steps (fall / ball lost) hold a freshly spawned
    # ball at spawn height; judge only envs that ran >= 40 steps uninterrupted.
    settled = env.episode_length_buf >= 40
    for t in (0, 1):
        zt = z[(tile == t) & settled]
        assert zt.numel() > N // 4, f"tile {t} got {zt.numel()} envs"
        assert torch.all(zt > BALL_RADIUS - 0.005), (t, zt.min().item())
        assert torch.all(zt < BALL_RADIUS + 0.01 + 0.005), (t, zt.max().item())
