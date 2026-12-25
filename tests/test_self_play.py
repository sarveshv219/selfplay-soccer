"""Self-play (A38): both robots are the same learner, seen from its own side."""

from __future__ import annotations

import math

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Joga-Match-Self"
N = 4


@pytest.fixture(scope="module")
def vec():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from joga.core.two_player import TwoPlayerVecEnv
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = N
    v = TwoPlayerVecEnv(RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0")))
    yield v
    v.close()


def _state(env, name):
    e = env.scene[name]
    ix = e.data.indexing
    q, v = e.data.data.qpos, e.data.data.qvel
    out = [q[:, ix.free_joint_q_adr].clone(), v[:, ix.free_joint_v_adr].clone()]
    if name != "ball":
        out += [e.data.joint_pos.clone(), e.data.joint_vel.clone()]
    return out


def _half_turn(pose, vel):
    """Rotate a free joint's state by pi about the world z axis (qvel: world linear,
    body angular)."""
    p, v = pose.clone(), vel.clone()
    p[:2] *= -1
    w, x, y, z = pose[3:]
    p[3:] = torch.stack([-z, -y, x, w])  # (0,0,0,1) * q
    v[:2] *= -1
    return p, v


def _write(env, name, st):
    """``st`` from ``_state``; MuJoCo qvel layout written directly."""
    e = env.scene[name]
    ix = e.data.indexing
    e.data.data.qpos[:, ix.free_joint_q_adr] = st[0]
    e.data.data.qvel[:, ix.free_joint_v_adr] = st[1]
    if name != "ball":
        e.write_joint_state_to_sim(st[2], st[3])


@torch.inference_mode()
def test_second_player_is_the_first_one_rotated(vec):
    """World 1 = world 0 turned by pi with the robots swapped: with swapped actions,
    player two there observes and earns what player one does in world 0, and back."""
    env = vec.unwrapped
    torch.manual_seed(0)
    vec.reset()
    for _ in range(10):  # some motion, so velocities are not zero
        vec.step(0.3 * torch.randn(2 * N, 29, device=env.device))
    s = {n: _state(env, n) for n in ("robot", "opp", "ball")}
    for mine, theirs in (("robot", "opp"), ("opp", "robot"), ("ball", "ball")):
        for a, b in zip(s[mine][2:], s[theirs][2:], strict=True):
            a[1] = b[0] if mine != "ball" else a[1]
    src = {n: [t[0].clone() for t in s[n][:2]] for n in s}
    for mine, theirs in (("robot", "opp"), ("opp", "robot"), ("ball", "ball")):
        s[mine][0][1], s[mine][1][1] = _half_turn(*src[theirs])
    env.sim.data.qacc_warmstart[:] = 0.0
    for n, st in s.items():
        _write(env, n, st)
    for n in ("teach", "opp_skill", "possession", "possession_p2"):
        env.command_manager.get_term(n).restart(torch.arange(N, device=env.device))
    ids = torch.arange(N, device=env.device)
    env.observation_manager.reset(ids)
    env.action_manager.reset(ids)
    for term in (env.reward_manager, vec._two.rewards):
        term.get_term_cfg("approach").func.restart(ids)
    # Sensor timers and swing peaks hold the earlier random motion: compare from equal ones.
    env.scene.reset(ids)
    for rm in (env.reward_manager, vec._two.rewards):
        rm.get_term_cfg("foot_swing_height").func.peak_heights[:] = 0.0

    for t in range(3):
        a = 0.3 * torch.randn(2, 29, device=env.device)
        act = torch.zeros(2 * N, 29, device=env.device)
        act[0], act[N] = a[0], a[1]          # world 0
        act[1], act[N + 1] = a[1], a[0]      # world 1, swapped
        obs, rew, done, _ = vec.step(act)
        assert not done.any()
        om = env.observation_manager
        for g in ("actor", "critic"):
            for i, j in ((0, N + 1), (N, 1)):
                at = 0
                for name, dim in zip(om.active_terms[g], om.group_obs_term_dim[g], strict=True):
                    x, y = obs[g][i, at:at + dim[0]], obs[g][j, at:at + dim[0]]
                    at += dim[0]
                    tol = 0.02 * max(1.0, float(x.abs().max()))
                    assert torch.allclose(x, y, atol=tol), (t, g, name, x, y)
        for rm_a, rm_b, i, j in ((env.reward_manager, vec._two.rewards, 0, 1),
                                 (vec._two.rewards, env.reward_manager, 0, 1)):
            for k, name in enumerate(rm_a.active_terms):
                x, y = float(rm_a._step_reward[i, k]), float(rm_b._step_reward[j, k])
                # A count of substeps over a force threshold: may differ by one.
                tol = 1.0 if name == "self_collisions" else 0.03
                assert math.isclose(x, y, rel_tol=0.03, abs_tol=tol), (t, name, x, y)
        # The trainer gets exactly these sums (one collision count = 1.0 x dt).
        assert torch.allclose(rew[[0, N]], rew[[N + 1, 1]], atol=env.step_dt + 2e-3)


def _place(env, name, xy, pitch=0.0):
    e = env.scene[name]
    pose = torch.zeros(N, 7, device=env.device)
    pose[:, 0], pose[:, 1] = xy
    pose[:, 2] = 0.76 if name != "ball" else 0.115
    pose[:, 3], pose[:, 5] = math.cos(pitch / 2), math.sin(pitch / 2)
    e.write_root_link_pose_to_sim(pose)
    e.write_root_link_velocity_to_sim(torch.zeros(N, 6, device=env.device))


@pytest.mark.parametrize("who", (0, 1))
@torch.inference_mode()
def test_a_fall_does_not_dodge_the_goal_after_it(vec, who):
    """v6 fell just before conceding: the fall ended its trajectory, so the goal was
    never charged to it. Both must land in the same unbroken trajectory."""
    env = vec.unwrapped
    vec.reset()
    down = math.radians(85)
    _place(env, "ball", (0.0, 0.0))
    _place(env, "robot", (-1.75, 0.0), pitch=down if who == 0 else 0.0)
    _place(env, "opp", (1.75, 0.0), pitch=down if who == 1 else 0.0)
    env.sim.forward()
    zero = torch.zeros(2 * N, 29, device=env.device)
    faller = torch.arange(2 * N, device=env.device) // N == who
    _, rew, done, extras = vec.step(zero)
    assert (rew[faller] < -4.0).all() and (rew[~faller] > -1.0).all()
    assert not done.any() and not extras["time_outs"].any()
    up = env.scene["robot" if who == 0 else "opp"].data.projected_gravity_b[:, 2]
    assert (up < -0.9).all()  # respawned upright
    _place(env, "ball", (-6.2 if who == 0 else 6.2, 0.0))  # over the faller's goal line
    env.sim.forward()
    _, rew, done, _ = vec.step(zero)
    assert (rew[faller] < -15).all() and (rew[~faller] > 15).all()
    assert not done.any()


@torch.inference_mode()
def test_goal_pays_one_side_and_charges_the_other(vec):
    env = vec.unwrapped
    vec.reset()
    _place(env, "ball", (6.2, 0.0))  # over player two's goal line
    env.sim.forward()
    _, rew, done, _ = vec.step(torch.zeros(2 * N, 29, device=env.device))
    assert (rew[:N] > 15).all() and (rew[N:] < -15).all()
    assert not done.any()


@pytest.mark.parametrize("who", (0, 1))
@torch.inference_mode()
def test_putting_the_ball_out_costs_only_the_last_toucher(vec, who):
    from joga.tasks.match.mdp.possession import ME, THEM
    env = vec.unwrapped
    vec.reset()
    _place(env, "robot", (-1.75, 0.0))
    _place(env, "opp", (1.75, 0.0))
    _place(env, "ball", (0.0, 3.3))
    env.sim.forward()
    for i, n in enumerate(("possession", "possession_p2")):
        env.command_manager.get_term(n).last[:] = ME if i == who else THEM
    _, rew, done, _ = vec.step(torch.zeros(2 * N, 29, device=env.device))
    rows = torch.arange(2 * N, device=env.device) // N
    assert (rew[rows == who] < -1.5).all() and (rew[rows != who] > -0.5).all(), rew
    assert not done.any()


@torch.inference_mode()
def test_time_limit_truncates_both_players(vec):
    env = vec.unwrapped
    vec.reset()
    env.episode_length_buf[:] = env.max_episode_length - 1
    _, _, done, extras = vec.step(torch.zeros(2 * N, 29, device=env.device))
    assert done.all() and extras["time_outs"].all()


def test_agent_has_the_std_floor_and_no_teacher():
    from joga.core.rl import SelfPlayRunner
    alg = load_rl_cfg(TASK).algorithm
    assert alg.action_std_min == 0.2 and alg.teacher_anneal_iters == 0 and not alg.init_actor
    assert load_runner_cls(TASK) is SelfPlayRunner
