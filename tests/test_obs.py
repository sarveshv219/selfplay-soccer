"""M1f — ball observation atoms on the real env (GPU; skipped without CUDA).

Hand-placed states: the robot root at several yaws *and* roll/pitch tilts, the
ball at random positions with random linear and angular velocity. Each term
must equal the hand computation R^T v (R = pelvis rotation matrix from
MuJoCo's own quat -> mat), so a yaw-only frame would fail on the tilted
cases. Group wiring: the actor carries pos + lin vel (6 dims), the critic adds
spin (9 dims).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg

from joga.core import mdp
from joga.core.obs import HISTORY

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

N = 8
TOL = 1e-5  # float32


def _quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, yaw]), "XYZ")
    return q


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg("Joga-Dribble")
    cfg.scene.num_envs = N
    e = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    e.reset()
    yield e
    e.close()


def test_ball_atoms_match_hand_computation(env):
    rng = np.random.default_rng(0)
    robot, ball = env.scene["robot"], env.scene["ball"]
    dev = env.device

    yaws = np.linspace(-math.pi, math.pi, N, endpoint=False)
    tilts = [(0.0, 0.0)] * (N // 2) + [(0.3, -0.2), (-0.25, 0.35), (0.4, 0.1), (-0.1, -0.4)]
    quats = np.stack([_quat(r, p, y) for (r, p), y in zip(tilts, yaws, strict=True)])
    r_pos = rng.uniform(-1, 1, (N, 3)) + [0, 0, 0.8]
    b_pos = r_pos + rng.uniform(-1.5, 1.5, (N, 3))
    b_vel = rng.uniform(-3, 3, (N, 6))

    t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    robot.write_root_link_pose_to_sim(t(np.concatenate([r_pos, quats], 1)))
    robot.write_root_link_velocity_to_sim(t(np.zeros((N, 6))))
    ball.write_root_link_pose_to_sim(t(np.concatenate([b_pos, np.tile([1, 0, 0, 0], (N, 1))], 1)))
    ball.write_root_link_velocity_to_sim(t(b_vel))
    env.sim.forward()

    rot = np.stack([np.array(_mat(q)).reshape(3, 3) for q in quats])
    want = {
        "pos": np.einsum("nji,nj->ni", rot, b_pos - r_pos),
        "lin": np.einsum("nji,nj->ni", rot, b_vel[:, :3]),
        "ang": np.einsum("nji,nj->ni", rot, b_vel[:, 3:]),
    }
    cfg = SceneEntityCfg("ball")
    got = {
        "pos": mdp.ball_pos_b(env, cfg), "lin": mdp.ball_lin_vel_b(env, cfg),
        "ang": mdp.ball_ang_vel_b(env, cfg),
    }
    for k in want:
        np.testing.assert_allclose(got[k].cpu().numpy(), want[k], atol=TOL, err_msg=k)

    # Discrimination: on the tilted rows a yaw-only frame gives a different
    # answer, so the check above would catch a yaw-frame implementation.
    yaw_rot = np.stack([np.array(_mat(_quat(0, 0, y))).reshape(3, 3) for y in yaws])
    yaw_pos = np.einsum("nji,nj->ni", yaw_rot, b_pos - r_pos)
    tilted = slice(N // 2, N)
    gap = np.abs(yaw_pos[tilted] - got["pos"].cpu().numpy()[tilted]).max(axis=1)
    assert np.all(gap > 0.01), gap


def _mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m


def test_group_wiring(env):
    terms = env.observation_manager.active_terms
    ball_actor = [n for n in terms["actor"] if n.startswith("ball_")]
    ball_critic = [n for n in terms["critic"] if n.startswith("ball_")]
    assert ball_actor == ["ball_pos_b", "ball_lin_vel_b"]
    assert ball_critic == ["ball_pos_b", "ball_lin_vel_b", "ball_ang_vel_b"]
    dims = env.observation_manager.group_obs_term_dim
    assert sum(d[0] for n, d in zip(terms["actor"], dims["actor"], strict=True)
               if n.startswith("ball_")) == 6 * HISTORY  # actor ball terms carry history
    assert sum(d[0] for n, d in zip(terms["critic"], dims["critic"], strict=True)
               if n.startswith("ball_")) == 9
