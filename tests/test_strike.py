"""M4 strike checks.

CPU (pure math, fake env objects):
- the state-bank transform round-trips, and re-placing an entry at a new xy
  and yaw keeps every heading-frame quantity;
- the strike-only rewards on hand-constructed states.

GPU (real Joga-Shoot env, 64 envs; skipped without CUDA):
- reset: ball at rest within the standing ranges, v_cmd within +-45 deg of
  the heading, speed in the stage-0 range, I_pre = 1;
- strike detector: a fast ball moving away does not count; a ball fired into
  a foot hull rebounding faster than 0.7 ||v_cmd|| does, and opens I_win for
  exactly ``window_steps`` steps; the steps-since-strike counter advances
  once per control step and ``after_strike`` fires at 2 s, as a time-out;
- the speed and ball-in-zone weight curricula switch at their iterations;
- the bank reset restores an entry at the sampled pose.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_apply_inverse,
    quat_from_euler_xyz,
    yaw_quat,
)

from joga.tasks.strike import env_cfg as strike
from joga.tasks.strike import mdp
from joga.tasks.strike.state_bank import (
    BANK_FIELDS,
    from_heading_frame,
    to_heading_frame,
)

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _random_state(n: int, g: torch.Generator) -> dict[str, torch.Tensor]:
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    quat = quat_from_euler_xyz(0.2 * r(n), 0.2 * r(n), math.pi * torch.rand(n, generator=g))
    base_pos = r(n, 3)
    base_pos[:, 2] = 0.75
    ball_pos = base_pos + 0.5 * r(n, 3)
    ball_pos[:, 2] = 0.11
    return dict(base_pos=base_pos, base_quat=quat, base_lin_vel=r(n, 3), base_ang_vel=r(n, 3),
                joint_pos=r(n, 29), joint_vel=r(n, 29), ball_pos=ball_pos,
                ball_lin_vel=r(n, 3), ball_ang_vel=r(n, 3))


def test_bank_round_trip_same_pose():
    s = _random_state(64, torch.Generator().manual_seed(0))
    entry = to_heading_frame(**s)
    assert set(entry) == set(BANK_FIELDS)
    qy = yaw_quat(s["base_quat"])
    yaw = 2 * torch.atan2(qy[:, 3], qy[:, 0])
    out = from_heading_frame(entry, s["base_pos"][:, :2], yaw)
    root, ball = out["robot_root"], out["ball_root"]
    torch.testing.assert_close(root[:, :3], s["base_pos"])
    # q and -q are the same rotation.
    sign = torch.sign(torch.sum(root[:, 3:7] * s["base_quat"], dim=1, keepdim=True))
    torch.testing.assert_close(sign * root[:, 3:7], s["base_quat"], atol=1e-5, rtol=0)
    torch.testing.assert_close(root[:, 7:10], s["base_lin_vel"], atol=1e-5, rtol=0)
    torch.testing.assert_close(root[:, 10:13], s["base_ang_vel"], atol=1e-5, rtol=0)
    torch.testing.assert_close(ball[:, :3], s["ball_pos"], atol=1e-5, rtol=0)
    torch.testing.assert_close(ball[:, 7:10], s["ball_lin_vel"], atol=1e-5, rtol=0)
    torch.testing.assert_close(ball[:, 10:13], s["ball_ang_vel"], atol=1e-5, rtol=0)


def test_bank_replacement_keeps_heading_frame_state():
    s = _random_state(64, torch.Generator().manual_seed(1))
    entry = to_heading_frame(**s)
    xy = torch.randn(64, 2)
    yaw = (torch.rand(64) * 2 - 1) * math.pi
    out = from_heading_frame(entry, xy, yaw)
    again = to_heading_frame(
        out["robot_root"][:, :3], out["robot_root"][:, 3:7], out["robot_root"][:, 7:10],
        out["robot_root"][:, 10:13], out["joint_pos"], out["joint_vel"],
        out["ball_root"][:, :3], out["ball_root"][:, 7:10], out["ball_root"][:, 10:13])
    for f in BANK_FIELDS:
        a, b = entry[f], again[f]
        if f == "base_quat_h":
            b = torch.sign(torch.sum(a * b, dim=1, keepdim=True)) * b
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0, msg=f)
    qy = yaw_quat(out["robot_root"][:, 3:7])
    torch.testing.assert_close(2 * torch.atan2(qy[:, 3], qy[:, 0]), yaw, atol=1e-5, rtol=0)
    torch.testing.assert_close(out["robot_root"][:, :2], xy)


def _fake_env(pre, win, cmd, ball_vel, base_vel=None, ball_pos=None, robot_quat=None,
              forces=None):
    n = len(pre)
    term = SimpleNamespace(pre=torch.tensor(pre), win=torch.tensor(win),
                           command=torch.tensor(cmd, dtype=torch.float32))
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=torch.zeros(n, 3),
        root_link_quat_w=robot_quat if robot_quat is not None else
        torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
        root_link_lin_vel_w=torch.tensor(base_vel or [[0.0, 0, 0]] * n)))
    ball = SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=torch.tensor(ball_pos or [[0.0, 0, 0.11]] * n),
        root_link_lin_vel_w=torch.tensor(ball_vel, dtype=torch.float32)))
    scene = {"robot": robot, "ball": ball}
    if forces is not None:
        scene["s"] = SimpleNamespace(data=SimpleNamespace(force_history=forces))
    return SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: term), scene=scene)


def test_exit_velocity_reward():
    env = _fake_env(pre=[False] * 3, win=[True, True, False],
                    cmd=[[3.0, 0, 0]] * 3,
                    ball_vel=[[3.0, 0, 0], [2.0, 0, 1.0], [3.0, 0, 0]])
    shoot = mdp.ball_exit_velocity(env, "c", delta_z=0.0)
    pas = mdp.ball_exit_velocity(env, "c", delta_z=0.2)
    torch.testing.assert_close(shoot, torch.tensor([1.0, math.exp(-1.0), 0.0]))
    torch.testing.assert_close(pas, torch.tensor([1.0, math.exp(-1.2), 0.0]))


def test_gated_rewards():
    env = _fake_env(pre=[True, False], win=[False, False], cmd=[[2.0, 0, 0]] * 2,
                    ball_vel=[[0.0, 0, 0]] * 2, base_vel=[[0.3, 0.4, 0.0]] * 2,
                    ball_pos=[[0.1, 0.0, 0.11]] * 2)
    torch.testing.assert_close(mdp.ball_in_strike_zone(env, "c"), torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(mdp.face_ball_pre(env, "c"), torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(mdp.stay_still_after_kick(env, "c"),
                               torch.tensor([0.0, math.exp(-2 * 0.5)]))
    torch.testing.assert_close(mdp.time_to_kick(env, "c"), torch.tensor([1.0, 0.0]))


def test_ball_contact_count_counts_links_over_substeps():
    f = torch.zeros(2, 3, 4, 3)  # [B, links, substeps, xyz]
    f[0, 0, 2, 0] = 6.0   # link 0 over threshold in one substep
    f[0, 1, 0, 2] = 4.0   # link 1 under threshold
    f[0, 2, 1, 1] = 5.5   # link 2 over
    f[1, 0, :, 0] = 9.0   # several substeps on one link count once
    env = _fake_env(pre=[True] * 2, win=[False] * 2, cmd=[[2.0, 0, 0]] * 2,
                    ball_vel=[[0.0, 0, 0]] * 2, forces=f)
    torch.testing.assert_close(mdp.ball_contact_count(env, "s", 5.0), torch.tensor([2.0, 1.0]))


# ---------------------------------------------------------------------------
# GPU: the real env
# ---------------------------------------------------------------------------

N = 64


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Joga-Shoot")
    cfg.scene.num_envs = N
    cfg.events.pop("push_robot")
    e = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    e.reset()
    yield e
    e.close()


def _yaw_frame(robot, v):
    return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), v)


@gpu
def test_reset_ranges(env):
    robot, ball = env.scene["robot"], env.scene["ball"]
    rel = _yaw_frame(robot, ball.data.root_link_pos_w - robot.data.root_link_pos_w)
    (xlo, xhi), (ylo, yhi) = strike.BALL_AHEAD_RANGE, strike.BALL_LATERAL_RANGE
    assert torch.all((rel[:, 0] >= xlo - 1e-4) & (rel[:, 0] <= xhi + 1e-4))
    assert torch.all((rel[:, 1] >= ylo - 1e-4) & (rel[:, 1] <= yhi + 1e-4))
    assert torch.all(ball.data.root_link_lin_vel_w.abs() < 1e-5)
    term = env.command_manager.get_term(strike.COMMAND)
    cmd_h = _yaw_frame(robot, term.command)
    angle = torch.atan2(cmd_h[:, 1], cmd_h[:, 0])
    assert torch.all(angle.abs() <= math.pi / 4 + 1e-4)
    speed = torch.norm(term.command[:, :2], dim=1)
    lo, hi = strike.SPEED_STAGES["shoot"][0]["speed"]
    assert torch.all((speed >= lo - 1e-5) & (speed <= hi + 1e-5))
    assert torch.all(term.pre) and not torch.any(term.win)


def _place_ball(env, pos, vel):
    ball = env.scene["ball"]
    state = torch.zeros(N, 13, device=env.device)
    state[:, :3] = pos
    state[:, 3] = 1.0
    state[:, 7:10] = vel
    ball.write_root_state_to_sim(state)
    env.sim.forward()


@gpu
def test_strike_detector(env):
    from joga.assets import FOOT_SITES

    env.reset()
    term = env.command_manager.get_term(strike.COMMAND)
    robot = env.scene["robot"]
    zero = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
    with torch.inference_mode():
        for _ in range(5):  # let the episode clock start (the detector skips step 0)
            env.step(zero)
        fwd = quat_apply(yaw_quat(robot.data.root_link_quat_w),
                         torch.tensor([[1.0, 0, 0]], device=env.device).expand(N, 3))
        # 1. Fast but untouched: the ball leaves at 10 m/s from 1 m ahead.
        p = robot.data.root_link_pos_w + 1.0 * fwd
        p[:, 2] = 0.12
        _place_ball(env, p, 10.0 * fwd)
        env.step(zero)
        assert torch.all(term.pre), "a fast ball without a foot touch counted as a strike"
        # 2. Fired into the left foot hull at 8 m/s: it rebounds off the foot.
        site = robot.data.site_pos_w[:, robot.site_names.index(FOOT_SITES[0])]
        p = site + 0.25 * fwd
        p[:, 2] = 0.115
        _place_ball(env, p, -8.0 * fwd)
        struck_at = torch.full((N,), -1, device=env.device)
        win_steps = torch.zeros(N, device=env.device)
        for k in range(30):
            env.step(zero)
            struck_at = torch.where((struck_at < 0) & ~term.pre, k, struck_at)
            win_steps += term.win.float()
        hit = struck_at >= 0
        assert hit.float().mean() > 0.9, f"only {hit.float().mean():.2f} of envs struck"
        assert torch.all(win_steps[hit] == term.cfg.window_steps)
        cmd = torch.norm(term.command[:, :2], dim=1)
        assert torch.all(term.peak_speed[hit] > term.cfg.speed_ratio * cmd[hit])
        # 3. Steps since the strike count control steps; after_strike fires at
        # AFTER_STRIKE_S. (Checked on the counter: zero action is not balance
        # control, so some hit robots fall before 2 s, and mjlab clears a
        # termination buffer when the env resets.)
        assert torch.all(term.steps_since[hit] == 29 - struck_at[hit])
        assert torch.all(term.steps_since[~hit] == -1)
        steps = round(strike.AFTER_STRIKE_S / env.step_dt)
        saved = term.steps_since.clone()
        for since, want in [(-1, False), (steps - 1, False), (steps, True)]:
            term.steps_since[:] = since
            assert torch.all(mdp.after_strike(env, strike.COMMAND, strike.AFTER_STRIKE_S) == want)
        term.steps_since[:] = saved
        assert env.termination_manager.get_term_cfg("after_strike").time_out


@gpu
def test_curricula(env):
    term_cfg = env.command_manager.get_term(strike.COMMAND).cfg
    zone = env.reward_manager.get_term_cfg("ball_in_strike_zone")
    spi = 24
    saved = env.common_step_counter
    try:
        for it, speed, weight in [(0, (1.5, 2.5), 1.5), (399, (1.5, 2.5), 1.5),
                                  (400, (1.5, 2.5), 1.0), (1_200, (1.5, 2.5), 0.5),
                                  (2_000, (2.0, 3.0), 0.5), (14_000, (6.0, 12.0), 0.5),
                                  (30_000, (6.0, 12.0), 0.5)]:
            env.common_step_counter = it * spi
            env.curriculum_manager.compute()
            assert tuple(term_cfg.speed_range) == speed, it
            assert zone.weight == weight, it
    finally:
        env.common_step_counter = saved
        env.curriculum_manager.compute()


@gpu
def test_bank_reset(tmp_path):
    from mjlab.envs import ManagerBasedRlEnv

    g = torch.Generator().manual_seed(2)
    s = _random_state(8, g)
    s["base_pos"][:, 2] = 0.78
    s["base_quat"] = quat_from_euler_xyz(torch.zeros(8), torch.zeros(8), torch.zeros(8))
    s["ball_pos"] = s["base_pos"] + torch.tensor([0.3, 0.1, 0.0])
    s["ball_pos"][:, 2] = 0.12
    s["joint_pos"] = torch.zeros(8, 29)
    s["joint_vel"] = torch.zeros(8, 29)
    bank = to_heading_frame(**s)
    path = tmp_path / "bank.pt"
    torch.save({**bank, "meta": {"test": "1"}}, path)
    cfg = strike.strike_env_cfg(bank_fraction=1.0, bank_path=path)
    cfg.scene.num_envs = 16
    e = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        e.reset()
        robot, ball = e.scene["robot"], e.scene["ball"]
        rel = _yaw_frame(robot, ball.data.root_link_pos_w - robot.data.root_link_pos_w)
        torch.testing.assert_close(rel[:, :2], torch.tensor([[0.3, 0.1]], device=e.device)
                                   .expand(16, 2), atol=1e-4, rtol=0)
        lin_h = _yaw_frame(robot, robot.data.root_link_lin_vel_w)
        # Every env's heading-frame pelvis velocity is one of the bank's rows.
        gap = (lin_h.cpu()[:, None] - bank["base_lin_vel_h"][None]).abs().amax(-1).amin(1)
        assert torch.all(gap < 1e-4), gap
        assert torch.allclose(robot.data.root_link_pos_w[:, 2].cpu(),
                              torch.tensor(0.78), atol=1e-4)
    finally:
        e.close()
