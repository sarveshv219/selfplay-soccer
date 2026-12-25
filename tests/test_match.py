"""MS-a — the 1v1 arena scene (CPU MuJoCo on the compiled Joga-Match-Zero scene)
plus pure-geometry checks of the arena and the match MDP helpers.

Contact checks place bodies by hand and read ``mj_forward``'s contact list:
robot-robot, robot-goal, ball-goal and both robots' foot-ball pairs.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg

from joga.assets import BALL_GEOM_NAME, FOOT_BALL_HULLS
from joga.assets.arena import (
    ARENA_GEOM_PREFIX,
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_DEPTH,
    GOAL_HEIGHT,
    GOAL_WIDTH,
    MARKING_PREFIX,
    goal_geoms,
)
from joga.assets.contacts import foot_ball_pair_names
from joga.core.mdp.kick import NEVER, kick_step
from joga.tasks.match.env_cfg import GOAL_LINE_X, HOME_X

TASK = "Joga-Match-Zero"


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 1
    return Scene(cfg.scene, device="cpu").compile()


def _free_qadr(m, entity: str) -> int:
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.joint(j).name.startswith(f"{entity}/"):
            return int(m.jnt_qposadr[j])
    raise KeyError(entity)


def _place(m, d, entity: str, xyz, yaw: float = 0.0) -> None:
    a = _free_qadr(m, entity)
    d.qpos[a:a + 3] = xyz
    if entity != "ball":
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


def _keyframe_data(m) -> mujoco.MjData:
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    return d


def _entity_of(m, g: int) -> str:
    name = m.geom(g).name
    if name.startswith(ARENA_GEOM_PREFIX):
        return "arena"
    body = m.body(m.geom_bodyid[g]).name
    return body.split("/")[0] if "/" in body else body


def _pairs(m, d) -> set[tuple[str, str]]:
    mujoco.mj_forward(m, d)
    out = set()
    for i in range(d.ncon):
        a, b = _entity_of(m, d.contact[i].geom1), _entity_of(m, d.contact[i].geom2)
        out.add(tuple(sorted((a, b))))
    return out


# -- arena geometry -----------------------------------------------------------

def test_goals_leave_the_mouth_and_the_pitch_open():
    boxes = goal_geoms()

    def hit(x, y, z):
        return any(abs(x - c[0]) <= h[0] and abs(y - c[1]) <= h[1] and abs(z - c[2]) <= h[2]
                   for _, c, h, _ in boxes)
    for e in (+1, -1):
        x = e * (FIELD_LENGTH / 2 + 0.05)
        for y in np.arange(-FIELD_WIDTH / 2, FIELD_WIDTH / 2, 0.05):
            assert hit(x, y, 1.0) == (GOAL_WIDTH / 2 < abs(y) < GOAL_WIDTH / 2 + 0.1), y
        assert hit(x, 0.0, GOAL_HEIGHT + 0.05)                          # crossbar
        assert hit(e * (FIELD_LENGTH / 2 + GOAL_DEPTH + 0.05), 0.0, 1.0)  # back
    assert all(abs(c[0]) - h[0] >= FIELD_LENGTH / 2 - 1e-9 for _, c, h, _ in boxes)


# -- compiled scene -------------------------------------------------------------

def test_reference_pose_has_robots_apart(model):
    """qpos0 (used before the first reset) must not stack the robots."""
    d = mujoco.MjData(model)
    assert _pairs(model, d) <= {("ball", "terrain")}
    assert model.qpos0[_free_qadr(model, "robot")] == pytest.approx(-HOME_X)
    assert model.qpos0[_free_qadr(model, "opp")] == pytest.approx(HOME_X)


def test_foot_ball_pairs_per_robot(model):
    names = {model.pair(i).name for i in range(model.npair)}
    for robot in ("robot", "opp"):
        assert set(foot_ball_pair_names(robot)) <= names
    assert model.npair == 2 * len(FOOT_BALL_HULLS)


def test_robot_robot_contact(model):
    d = _keyframe_data(model)
    _place(model, d, "robot", [-0.2, 0.0, 0.76])
    _place(model, d, "opp", [0.2, 0.0, 0.76], yaw=np.pi)
    _place(model, d, "ball", [0.0, 1.5, 0.11])
    assert ("opp", "robot") in _pairs(model, d)


def test_goal_contacts_and_open_lines(model):
    d = _keyframe_data(model)
    post = (GOAL_LINE_X, GOAL_WIDTH / 2 + 0.05)
    _place(model, d, "robot", [post[0] + 0.05, post[1], 0.76])
    assert ("arena", "robot") in _pairs(model, d)
    d = _keyframe_data(model)
    _place(model, d, "ball", [post[0] - 0.05, post[1], 0.11])
    assert ("arena", "ball") in _pairs(model, d)
    # Through the mouth and over a touchline: nothing in the way.
    for xy in ((GOAL_LINE_X + 0.05, 0.0), (0.0, FIELD_WIDTH / 2 + 0.05)):
        _place(model, d, "ball", [*xy, 0.11])
        assert ("arena", "ball") not in _pairs(model, d)


def test_markings_never_collide(model):
    marks = [i for i in range(model.ngeom) if model.geom(i).name.startswith(MARKING_PREFIX)]
    assert marks and not model.geom_contype[marks].any() and not model.geom_conaffinity[marks].any()


def test_ball_keeps_priority(model):
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"ball/{BALL_GEOM_NAME}")
    assert model.geom_priority[ball] > np.delete(model.geom_priority, ball).max()


# -- shared kick detector (moved from the strike command) -------------------------

def test_kick_step_needs_recent_touch_and_speed():
    age = torch.tensor([NEVER, NEVER, 0, NEVER])
    touched = torch.tensor([True, True, False, False])
    live = torch.tensor([True, True, True, False])
    speed = torch.tensor([6.0, 1.0, 6.0, 9.0])
    age, kicked = kick_step(age, touched, live, speed, torch.full((4,), 8.0),
                            touch_steps=2, speed_ratio=0.7)
    # env0: touch + 6 > 5.6 -> kick; env1: too slow; env2: touched last step
    # (age 1 < 2) and fast -> kick; env3: not live.
    assert kicked.tolist() == [True, False, True, False]
    assert age.tolist()[:3] == [0, 0, 1]


# -- student warm start ---------------------------------------------------------

def test_warm_start_reproduces_dribble_without_game_inputs():
    """After the warm start, the student on an obs whose game block is 0 equals
    the dribble actor on the same proprio/ball with its command + heading
    block at 0 (both before the normalizer's first update)."""
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    from joga.core.rl import FrozenActor, joga_agent_cfg, warm_start_actor
    from joga.tasks.match.env_cfg import DRIBBLE_CKPT, WARM_START_COLUMNS

    if not DRIBBLE_CKPT.is_file():
        pytest.skip("dribble checkpoint absent")
    a = {k: v for k, v in vars(joga_agent_cfg("x").actor).items() if k in
         ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")}
    obs0 = TensorDict({"actor": torch.zeros(1, 339)}, batch_size=[1])
    student = MLPModel(obs0, {"actor": ["actor"]}, "actor", 29, **a)
    warm_start_actor(student, DRIBBLE_CKPT, WARM_START_COLUMNS)
    teacher = FrozenActor(DRIBBLE_CKPT)
    torch.manual_seed(0)
    src = torch.randn(64, 309)
    (p0, p1, p2), (b0, b1, b2) = WARM_START_COLUMNS
    src[:, p1:b0] = teacher.mean[0, p1:b0]  # command + heading at their normalizer mean (0 after norm)
    dst = torch.zeros(64, 339)
    dst[:, p2:p2 + p1 - p0] = src[:, p0:p1]
    dst[:, b2:b2 + b1 - b0] = src[:, b0:b1]
    with torch.no_grad():
        out_s = student(TensorDict({"actor": dst}, batch_size=[64]))
    assert torch.allclose(out_s, teacher(src), atol=1e-4)
    assert int(student.obs_normalizer.count) == 0


# -- selector / possession / shaping on a built env ---------------------------------

@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = 4
    e = ManagerBasedRlEnv(cfg, device="cuda:0")
    e.reset()
    yield e
    e.close()


def _set(env, entity: str, xy, yaw: float = 0.0, vel_xy=(0.0, 0.0)):
    ent = env.scene[entity]
    n = env.num_envs
    pose = torch.zeros(n, 7, device=env.device)
    pose[:, 0], pose[:, 1] = xy
    pose[:, 2] = 0.76 if entity != "ball" else 0.115
    pose[:, 3], pose[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    ent.write_root_link_pose_to_sim(pose)
    v = torch.zeros(n, 6, device=env.device)
    v[:, 0], v[:, 1] = vel_xy
    ent.write_root_link_velocity_to_sim(v)
    env.sim.forward()


@torch.inference_mode()
def test_ready_to_shoot_geometry(env):
    sel = env.command_manager.get_term("teach")  # learner attacks +x (goal at x = 6)
    _set(env, "robot", (4.0, 0.0), yaw=0.0)
    _set(env, "ball", (4.4, 0.0))
    assert sel.ready_to_shoot().all()          # zone, facing goal, 1.6 m away
    _set(env, "robot", (4.4, 0.0), yaw=np.pi / 2)
    _set(env, "ball", (4.4, 0.4))
    assert not sel.ready_to_shoot().any()      # ball in zone but goal 90 deg off the heading
    _set(env, "robot", (3.4, 0.0), yaw=0.0)
    _set(env, "ball", (3.8, 0.0))
    assert not sel.ready_to_shoot().any()      # 2.2 m > shoot_dist
    _set(env, "robot", (4.0, 0.0), yaw=0.0)
    _set(env, "ball", (5.0, 0.0))
    assert not sel.ready_to_shoot().any()      # 1.0 m ahead: outside the zone


@torch.inference_mode()
def test_kl_gate_bounds(env):
    from joga.tasks.match.env_cfg import GATE
    from joga.tasks.match.mdp import kl_gate
    kw = {"robot": "robot", "ball": "ball", **GATE}
    _set(env, "robot", (0.0, 0.0), yaw=0.0)
    for xy, v, want in (((2.9, 0.0), (0, 0), 1.0), ((3.1, 0.0), (0, 0), 0.0),
                        ((0.0, 1.0), (0, 0), 0.0), ((-1.0, 0.0), (0, 0), 0.0),
                        ((1.0, 0.0), (2.9, 0), 1.0), ((1.0, 0.0), (3.1, 0), 0.0)):
        _set(env, "ball", xy, vel_xy=v)
        assert kl_gate(env, **kw).tolist() == [want] * env.num_envs, (xy, v)


@torch.inference_mode()
def test_approach_potential_is_telescoping(env):
    """Sum of gamma Phi(s') - Phi(s) over a path equals gamma^k Phi_end - Phi_0
    up to the discount terms; with gamma = 1 it is exactly Phi_end - Phi_0."""
    from types import SimpleNamespace

    from joga.tasks.match.mdp import ApproachBallPotential
    term = ApproachBallPotential(SimpleNamespace(params={}), env)
    term.reset()
    kw = dict(command_name="possession", scale=0.1, gamma=1.0,
              ball_cfg=SceneEntityCfg_("ball"), robot_cfg=SceneEntityCfg_("robot"))
    _set(env, "robot", (0.0, 0.0))
    total = torch.zeros(env.num_envs, device=env.device)
    for x in (3.0, 2.0, 1.5, 0.5):
        _set(env, "ball", (x, 0.0))
        total += term(env, **kw)
    # loose ball (possession reset state): Phi = -0.1 d; first call gives 0.
    assert torch.allclose(total, torch.full_like(total, -0.1 * 0.5 + 0.1 * 3.0), atol=1e-5)


def SceneEntityCfg_(name):  # noqa: N802
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    return SceneEntityCfg(name)


# -- referee: play goes on (restarts inside the episode) ---------------------------

def _step(env):
    a = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    _, rew, term, trunc, _ = env.step(a)
    return rew, term | trunc


@torch.inference_mode()
def test_goal_restarts_play(env):
    """Ball in the +x goal: the learner is paid GOAL_REWARD once (goal_for), the episode goes
    on, and the next frame is a kickoff (ball near the centre, robots in their
    halves)."""
    from joga.tasks.match.env_cfg import BALL_X_RANGE, GOAL_REWARD, LEARNER_X_RANGE
    env.reset()
    _step(env)
    ref = env.event_manager.get_term_cfg("referee").func
    t0 = env.episode_length_buf.clone()
    _set(env, "ball", (GOAL_LINE_X + 0.3, 0.0))
    _, done = _step(env)
    assert not done.any()
    assert (env.episode_length_buf == t0 + 1).all()
    assert ref.fired["goals_for"].all() and (ref.counts["goals_for"] == 1).all()
    assert torch.allclose(env.reward_manager._episode_sums["goal_for"],
                          torch.full((env.num_envs,), GOAL_REWARD, device=env.device))
    ball = env.scene["ball"].data.root_link_pos_w
    assert (ball[:, 0].abs() <= BALL_X_RANGE[1] + 0.05).all(), ball
    rx = env.scene["robot"].data.root_link_pos_w[:, 0]
    assert ((rx >= LEARNER_X_RANGE[0] - 0.05) & (rx <= LEARNER_X_RANGE[1] + 0.05)).all(), rx
    _, done = _step(env)
    assert not ref.fired["goals_for"].any()  # not counted twice


@torch.inference_mode()
def test_fallen_opponent_respawns(env):
    """A fallen opponent is put back upright in its half, clear of the learner and
    the ball, and the episode goes on."""
    from joga.tasks.match.env_cfg import FALL_ANGLE, RESPAWN_CLEARANCE
    env.reset()
    _step(env)
    ref = env.event_manager.get_term_cfg("referee").func
    opp = env.scene["opp"]
    pose = torch.zeros(env.num_envs, 7, device=env.device)
    pose[:, 0], pose[:, 2] = 1.5, 0.2
    pose[:, 3], pose[:, 4] = np.cos(np.pi / 4), np.sin(np.pi / 4)  # rolled 90 deg
    opp.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    _, done = _step(env)
    assert not done.any()
    assert ref.fired["opp_respawns"].all()
    g = opp.data.projected_gravity_b
    assert (torch.acos((-g[:, 2]).clamp(-1, 1)) < FALL_ANGLE / 2).all(), g
    o = opp.data.root_link_pos_w[:, :2]
    for other in ("robot", "ball"):
        d = (o - env.scene[other].data.root_link_pos_w[:, :2]).norm(dim=1)
        assert (d >= RESPAWN_CLEARANCE - 0.1).all(), (other, d)
    assert (o[:, 0] > 0.5).all(), o


# -- ball out of play (A39) ------------------------------------------------------------

OUT = {  # where the ball crosses, who touched it last -> where the other robot gets it
    "touchline": ((1.0, 3.3), "robot", (1.0, 2.7)),
    "own_touchline": ((-2.0, -3.3), "opp", (-2.0, -2.7)),
    "wide_shot": ((6.3, 1.2), "robot", (5.0, 1.2)),            # goal kick for opp
    "corner": ((-6.3, -1.2), "robot", (-5.0, -2.7)),           # learner over its own line
    "corner_for_learner": ((6.3, 1.2), "opp", (5.0, 2.7)),
}


@pytest.mark.parametrize("case", OUT)
@torch.inference_mode()
def test_ball_out_costs_the_last_toucher_and_gives_the_other_the_ball(env, case):
    from joga.tasks.match.env_cfg import FREE_KICK, OUT_PENALTY, POSSESSION_RADIUS
    from joga.tasks.match.mdp.possession import ME, THEM
    where, by, spot = OUT[case]
    taker, sign = ("opp", -1) if by == "robot" else ("robot", +1)
    env.reset()
    _step(env)
    _set(env, "robot", (-1.5, 0.0))
    _set(env, "opp", (1.5, 0.0), yaw=np.pi)
    _set(env, by, (spot[0] + sign * 0.5, spot[1]))  # in the taker's way
    _set(env, "ball", where)
    pos = env.command_manager.get_term("possession")
    pos.last[:] = ME if by == "robot" else THEM
    before = env.reward_manager._episode_sums["ball_out"].clone()
    _, done = _step(env)
    assert not done.any()
    paid = env.reward_manager._episode_sums["ball_out"] - before
    want = -OUT_PENALTY if by == "robot" else 0.0
    assert torch.allclose(paid, torch.full_like(paid, want), atol=1e-4)

    xy = {n: env.scene[n].data.root_link_pos_w[:, :2] for n in ("robot", "opp", "ball")}
    at = torch.tensor(spot, device=env.device)
    assert torch.allclose(xy["ball"], at.expand_as(xy["ball"]), atol=0.03), xy["ball"]
    assert (env.scene["ball"].data.root_link_lin_vel_w.norm(dim=1) < 0.3).all()
    d = (xy[taker] - at).norm(dim=1)
    assert ((d > 0.35) & (d < POSSESSION_RADIUS)).all(), d
    goal = torch.tensor([sign * GOAL_LINE_X, 0.0], device=env.device)
    h = env.scene[taker].data.heading_w
    u = torch.nn.functional.normalize(goal - at, dim=0)
    assert (torch.cos(h) * u[0] + torch.sin(h) * u[1] > 0.98).all()      # faces the goal
    assert ((xy[by] - at).norm(dim=1) > FREE_KICK["distance"] - 0.1).all()
    _step(env)
    assert (pos.state[:, 0 if taker == "robot" else 1] == 1).all()       # and has the ball


@torch.inference_mode()
def test_ball_out_is_a_kickoff_without_a_toucher_or_an_opponent(half_env):
    from joga.tasks.match.env_cfg import BALL_X_RANGE
    from joga.tasks.match.mdp.possession import ME, NOBODY
    env = half_env
    n = env.num_envs
    pos = env.command_manager.get_term("possession")
    absent = torch.arange(n, device=env.device) >= n // 2
    for last, kickoff in ((NOBODY, torch.ones_like(absent)), (ME, absent)):
        env.reset()
        _step(env)
        _set(env, "ball", (3.0, 3.3))
        pos.last[:] = last
        _step(env)
        x = env.scene["ball"].data.root_link_pos_w[:, 0].abs()
        assert ((x <= BALL_X_RANGE[1] + 0.05) == kickoff).all(), x


# -- opponent presence (A36) ---------------------------------------------------------

@pytest.fixture
def half_env(env):
    """Opponent in the first half of the envs only; restored afterwards."""
    p = env.event_manager.get_term_cfg("opp_presence").params
    p["prob"] = 0.5
    with torch.inference_mode():
        env.reset()
    yield env
    p["prob"] = 1.0
    with torch.inference_mode():
        env.reset()


def _cols(env, group: str, term: str) -> slice:
    om = env.observation_manager
    a = 0
    for name, dim in zip(om.active_terms[group], om.group_obs_term_dim[group], strict=True):
        if name == term:
            return slice(a, a + dim[0])
        a += dim[0]
    raise KeyError(term)


def test_norm_floor_covers_the_opponent_columns(env):
    """NORM_STD_FLOOR is exactly the learner-side inputs that are constant without
    an opponent."""
    from joga.tasks.match.env_cfg import NORM_STD_FLOOR
    got = {"actor": set(), "critic": set()}
    for net, a, b, _ in NORM_STD_FLOOR:
        got[net] |= set(range(a, b))
    r = lambda s: set(range(s.start, s.stop))  # noqa: E731
    assert got["actor"] == r(_cols(env, "actor", "opponent"))
    theirs = _cols(env, "critic", "possession").start + 1
    assert got["critic"] == (r(_cols(env, "critic", "opponent"))
                             | r(_cols(env, "critic", "opp_lin_vel"))
                             | r(_cols(env, "critic", "opp_gravity")) | {theirs})


@torch.inference_mode()
def test_absent_opponent_is_parked_and_reads_zero(half_env):
    from joga.tasks.match.env_cfg import PARK_XY
    env = half_env
    n = env.num_envs
    here = torch.arange(n, device=env.device) < n // 2
    ref = env.event_manager.get_term_cfg("referee").func

    def check():
        x = env.scene["opp"].data.root_link_pos_w
        assert (x[here, 0] < GOAL_LINE_X).all() and ((x[~here, 0] - PARK_XY[0]).abs() < 1.0).all(), x
        for g, terms in (("actor", ("opponent",)),
                         ("critic", ("opponent", "opp_lin_vel", "opp_gravity"))):
            for t in terms:
                o = env.obs_buf[g][:, _cols(env, g, t)]
                assert (o[~here] == 0).all(), (g, t)
                if t != "opp_lin_vel":  # a present opponent is at rest at a kickoff
                    assert (o[here] != 0).any(dim=1).all(), (g, t)

    for _ in range(3):
        _step(env)
    check()
    _set(env, "ball", (GOAL_LINE_X + 0.3, 0.0))  # a goal: the kickoff must re-park the absent ones
    _step(env)
    assert ref.fired["goals_for"].all()
    log = env.extras["log"]
    assert float(log["Match/goals_for_opp"]) == float(log["Match/goals_for_solo"]) \
        == env.max_episode_length
    check()
    # A fallen absent opponent is left alone; a present one respawns.
    opp = env.scene["opp"]
    pose = opp.data.root_link_pose_w.clone()
    pose[:, 2], pose[:, 3:] = 0.2, 0.0
    pose[:, 3], pose[:, 4] = np.cos(np.pi / 4), np.sin(np.pi / 4)
    opp.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    _step(env)
    assert (ref.fired["opp_respawns"] == here).all()


def test_presence_ramp():
    from types import SimpleNamespace

    from joga.tasks.match.env_cfg import OPP_PHASE_IN, TEACHER_ANNEAL_ITERS
    from joga.tasks.match.mdp import presence_ramp
    params = {"prob": 1.0}
    em = SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(params=params))
    a, b = OPP_PHASE_IN
    assert a > TEACHER_ANNEAL_ITERS
    for it, want in ((0, 0.0), (a, 0.0), ((a + b) / 2, 0.5), (b, 1.0), (2 * b, 1.0)):
        presence_ramp(SimpleNamespace(common_step_counter=it * 24, event_manager=em), None,
                      "opp_presence", a, b, steps_per_iteration=24)
        assert params["prob"] == want


def test_play_always_has_an_opponent_and_training_ramps():
    play, train = load_env_cfg("Joga-Match", play=True), load_env_cfg("Joga-Match")
    assert not play.curriculum and play.events["opp_presence"].params["prob"] == 1.0
    assert set(train.curriculum) == {"opp_presence"}


def test_play_camera_is_fixed_to_the_pitch():
    cfg = load_env_cfg("Joga-Match", play=True)
    assert cfg.viewer.origin_type == cfg.viewer.OriginType.WORLD


@torch.inference_mode()
def test_blowup_stays_inside_the_observation_limits(env):
    """A huge joint velocity (what a bad physics step leaves) is clipped in every group."""
    from joga.tasks.match.env_cfg import OBS_LIMITS
    robot = env.scene["robot"]
    robot.write_joint_velocity_to_sim(torch.full_like(robot.data.joint_vel, 1e7))
    env.sim.forward()
    env.sim.sense()
    for group in ("actor", "critic", "teacher_in"):
        obs = env.observation_manager.compute_group(group, update_history=True)
        for name, limit in OBS_LIMITS.items():
            if name in env.observation_manager.active_terms[group]:
                assert obs[:, _cols(env, group, name)].abs().max() <= limit, (group, name)
        assert obs[:, _cols(env, group, "joint_vel")].max() == OBS_LIMITS["joint_vel"]
    env.reset()


BOUNDED_TERMS = {
    "projected_gravity", "opp_gravity", "heading",  # unit vectors
    "actions",  # network output on clipped inputs
    "command", "possession",  # commands the env sets itself
    "foot_contact", "foot_air_time",  # flag; at most the episode length
    "foot_contact_forces",  # log-compressed
}


@pytest.mark.parametrize("task", [TASK, "Joga-Match-Self"])
def test_every_learned_input_is_limited(task):
    """A term missing here is how v6 lost its position, goal and opponent inputs."""
    from joga.tasks.match.env_cfg import OBS_LIMITS
    groups = load_env_cfg(task).observations
    for group in ("actor", "critic"):
        for name, term in groups[group].terms.items():
            assert name in BOUNDED_TERMS or term.clip == (-OBS_LIMITS[name], OBS_LIMITS[name]), name


@torch.inference_mode()
def test_robot_thrown_off_the_pitch_stays_inside_the_limits(env):
    """Either robot at 1e7 m and 1e7 m/s: the bug that blinded v6."""
    om = env.observation_manager
    for entity in ("robot", "opp"):
        robot = env.scene[entity]
        pose = robot.data.root_link_pose_w.clone()
        pose[:, :2] = 1e7
        robot.write_root_link_pose_to_sim(pose)
        robot.write_root_link_velocity_to_sim(torch.full((env.num_envs, 6), 1e7, device=env.device))
        env.sim.forward()
        env.sim.sense()
        for group in ("actor", "critic"):
            obs = om.compute_group(group, update_history=True)
            assert obs.isfinite().all()
            for name in ("opponent",) if entity == "opp" else ("field_pose", "goals", "opponent"):
                assert obs[:, _cols(env, group, name)].abs().max() == 20.0, (entity, group, name)
        env.reset()


def test_reward_limit_is_above_every_event_reward():
    from joga.tasks.match import env_cfg as m
    assert m.REWARD_LIMIT > 2 * (m.GOAL_REWARD + m.FALL_PENALTY) * 0.99
    assert m.match_agent_cfg().algorithm.reward_limit == m.REWARD_LIMIT


@pytest.mark.parametrize("task", ["Joga-Match", "Joga-Match-Self"])
def test_shaping_discount_is_the_trainers(task):
    """Potential shaping only leaves the optimum alone with the trainer's gamma."""
    from mjlab.tasks.registry import load_rl_cfg
    gamma = load_rl_cfg(task).algorithm.gamma
    assert gamma == load_env_cfg(task).rewards["approach"].params["gamma"]
