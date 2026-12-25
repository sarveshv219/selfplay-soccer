"""Joga 1v1 match (PLAN.md §4 MS, option A): the learner (entity ``robot``)
plays a frozen opponent (entity ``opp``) on an open pitch.

Built on the shared skill scaffold (``joga.tasks._base``); this file adds:

- scene:     plane terrain with every env origin at 0, the pitch
             (``joga.assets.arena``), the opponent G1 with its own foot-ball pairs.
- actions:   the learner's 29 joint targets (unchanged); the opponent's term is
             *driven* (``action_dim`` 0), its actions come from ``opponent``:
             the rule bot (frozen dribble + shoot) or zero (hold the default pose).
- commands:  a skill selector per robot (the rule bot's choice of skill and its
             command); possession state.
- obs:       ``actor`` = the student (proprio + game block + ball, 113 x 3);
             ``critic`` = privileged mirror; ``teacher_in`` / ``opp_in`` = the
             skill layout (309) for each robot with the selector's command;
             ``teacher`` = the KL target (29) and gate (1).
- presence:  no opponent while the teacher is on, then phased in over training
             (``mdp.presence``, a curriculum; play builds always have one).
- rewards:   goal for + / against - (GOAL_REWARD), zero-sum possession, a chase-the-ball
             approach potential, penalties for a fall and for putting the ball out, and the Table II regularizers.
- restarts:  play goes on after a goal (kickoff), a ball out of play (the other
             robot's ball where it went out) and an opponent fall (the opponent respawns): ``mdp.Referee``, a step event.
- ends:      learner fall (terminal), time limit (truncation). Nothing else.

Every match number is in this file (one config per skill); values not from the
paper are ASSUMPTIONS A32-A39.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from joga.assets import (
    BALL_BODY_NAME,
    BALL_GEOM_NAME,
    FOOT_BALL_HULLS,
    FOOT_SITES,
    G1_NO_LOAD_SPEED,
    TORSO_ANG_VEL_SENSOR,
    TORSO_UPVECTOR_SENSOR,
    foot_ball_contacts,
    foot_ball_pair_names,
    joga_g1_robot_cfg,
)
from joga.assets.arena import (
    FIELD_LENGTH,
    FIELD_WIDTH,
    GOAL_HEIGHT,
    GOAL_WIDTH,
    add_arena,
)
from joga.assets.ball import BALL_RADIUS
from joga.core import mdp as core_mdp
from joga.core.actions import DrivenJointPositionActionCfg, ZeroDriverCfg
from joga.core.obs import HISTORY, T, actor_group, ball_state_terms, grp, proprio_terms
from joga.core.paths import DATA_ROOT
from joga.core.rl import joga_agent_cfg
from joga.core.two_player import P2, PLAYER_TWO, PlayerTwo, mirror_term
from joga.tasks._base import ball_cfg, joga_base_env_cfg, play_overrides
from joga.tasks.match import mdp

__all__ = ["DRIBBLE_CKPT", "SHOOT_CKPT", "REWARD_WEIGHTS", "WARM_START_COLUMNS",
           "match_agent_cfg", "match_env_cfg", "self_play_agent_cfg"]

TEACH = "teach"
"""The learner's selector: the KL teacher's skill and command; also the speed
gate of the reused pose regularizer."""
OPP_SKILL = "opp_skill"
POSSESSION = "possession"
POSSESSION_P2 = "possession_p2"
OPP = "opp"
OPP_ACTION = "opp_joint_pos"
ROOT_BODY = "pelvis"

EPISODE_LENGTH_S = 30.0
"""20 s on the 6 x 4 m pitch (v1-v6); an attack takes longer on 12 x 6 m (A39)."""
GOAL_LINE_X = FIELD_LENGTH / 2

PLAY_CAMERA = {"lookat": (0.0, 0.0, 0.5), "distance": 12.5, "azimuth": 90.0,
               "elevation": -35.0, "fovy": 40.0}
"""Play builds: sideline view with the whole pitch and both goals in frame at 16:9.
Chosen by eye among rendered candidates."""

DRIBBLE_CKPT = DATA_ROOT / "skills" / "dribble.pt"
"""m2_paper model_29999 (notes/M2.md)."""
SHOOT_CKPT = DATA_ROOT / "skills" / "shoot.pt"
"""m4_shoot_dsc model_19999 (notes/M4.md §6)."""

# Kickoff (A32): each robot in its own half facing the ball; ball at rest near the centre.
HOME_X = 2.0
"""Each robot's default root x is -HOME_X (learner) / +HOME_X (opponent), so the
compiled model has them apart; reset ranges are offsets from home."""
LEARNER_X_RANGE = (-3.0, -1.0)
ROBOT_Y_RANGE = (-1.5, 1.5)
"""Not stretched with the pitch: the frozen skills only know a ball up to ~3 m away (GATE)."""
BALL_X_RANGE = (-0.4, 0.4)
BALL_Y_RANGE = (-1.5, 1.5)
BALL_SPAWN_Z = BALL_RADIUS + 0.005
KICKOFF_YAW_NOISE = 0.5
"""Each robot faces the ball +- U[0.5 rad]. Measured (2026-12-11, 256 envs, teacher-
driven learner vs a passive opponent): with any yaw the learner fell in 70% of
first episodes (the frozen skills never saw the ball behind them); facing the
ball, 28%."""

# Ball out of play (A39): a penalty for the last toucher, the other robot's ball.
OUT_PENALTY = 2.0
"""A tenth of a goal: a wild shot costs something, a fair one is still worth it."""
FREE_KICK = {"touch_inset": 0.3, "goal_inset": 1.0, "taker": 0.45, "distance": 1.5}
"""``mdp.FreeKick`` distances. The taker's 0.45 is inside POSSESSION_RADIUS and the
dribble skill's trained 0.4-1.0 m."""
SHOOT_DIST = 2.0
"""Both selectors shoot from this close to the goal. At 3.0 on the 6 m pitch the
teacher shot from kickoff and v5 never learned to carry the ball (notes/MS.md)."""

FALL_ANGLE = math.radians(70.0)
"""mjlab's fell_over limit, used for both robots."""

# Rewards (A34). mjlab scales every term by weight x dt.
GOAL_REWARD = 20.0
FALL_PENALTY = 5.0
"""v3 (A34). At 1 / 1 the regularizers outweighed play and v2 stood still once the
teacher was gone: attacking gained 3.1 goals per 20 s, but lost 23.5 in
REGULARIZER_WEIGHTS terms and 4.7 in falls (model_2500 vs model_9999,
notes/MS.md). 20 / 5 alone did not fix it: discounted and with action noise,
standing still led with the rule bot on the pitch (v3, notes/MS.md)."""
POSSESSION_EPISODE_TOTAL = 0.5
"""Holding the ball for a whole episode; far below one goal."""
POSSESSION_RADIUS = 0.5
APPROACH_SCALE = 0.1
"""Phi = -0.1 per metre to the ball while the learner does not have it: a 3 m
approach is worth 0.3."""

# Rule-bot variety (A33): a new line of attack at every kickoff / respawn.
OPP_AIM_Y = GOAL_WIDTH / 2 - 0.25
"""Aim point y ~ U[+-0.5 m] on the learner's goal line: the 1.5 m mouth less 0.25 m
per side (about two ball radii), so an on-target shot stays inside the posts."""
OPP_DRIBBLE_SPEED_RANGE = (1.0, 2.0)
"""Upper end = the dribble skill's trained maximum (dribble SPEED_RANGE); the lower
end is chosen (an attack slower than 1 m/s is not pressure)."""

# Respawn of a fallen opponent (A32).
RESPAWN_CLEARANCE = 1.0
"""Respawn spot at least this far (m) from the learner and from the ball."""
RESPAWN_TRIES = 4

REGULARIZER_WEIGHTS = {
    # Table II terms shared by the dribble and strike columns.
    "upright": 1.0,
    "pose": 1.0,
    "foot_clearance": -2.0,
    "dof_pos_limits": -1.0,
    "self_collisions": -1.0,
    "feet_too_close": -1.0,
    "foot_swing_height": -0.25,
    "foot_slip": -0.1,
    "action_rate_l2": -0.1,
    "body_ang_vel": -0.05,
    "angular_momentum": -0.02,
    "soft_landing": -1e-5,
}

# KL gate (A35): the skills' trained states.
GATE = {"max_dist": 3.0, "max_bearing": math.pi / 2, "max_ball_speed": 3.0}

# Student warm start and teacher term (A35).
_PROPRIO = HISTORY * (3 + 3 + 29 + 29 + 29)
"""torso ang vel, gravity, joint pos, joint vel, last action; x history."""
_SKILL_CMD = HISTORY * (2 + 2)
"""Skill layout: command + heading, replaced in the student by the game block."""
_GAME = HISTORY * (4 + 4 + 6)
_BALL = HISTORY * (3 + 3)
WARM_START_COLUMNS = (
    (0, _PROPRIO, 0),
    (_PROPRIO + _SKILL_CMD, _PROPRIO + _SKILL_CMD + _BALL, _PROPRIO + _GAME),
)
"""(src_start, src_stop, dst_start): proprio and ball columns of the dribble
actor (309) -> the student (339); the game block starts at weight 0."""
TEACHER_COEF = 1.0
TEACHER_ANNEAL_ITERS = 3000
GAMMA = 0.995
"""Table I has 0.99 (about 2 s ahead). On the 12 m pitch a goal is ~5 s from kickoff:
at 0.99 the teacher's discounted return there is 3.3, less than the 4.0 that standing
still could earn from upright + pose; at 0.995 it is 10.2 against 8.0 (notes/MS.md)."""
ENTROPY_COEF = 0.0
"""Table I has 0.01; with it the action std grew to 0.84-1.14 in v3, with 0 it
stayed at 0.50 (200 iterations, notes/MS.md)."""

# Opponent presence (A36).
OPP_PRESENCE = "opp_presence"
OPP_PHASE_IN = (3500, 6500)
"""No opponent before the first iteration (500 after the teacher is off: the check
that the student keeps scoring alone), in every env from the second."""
PARK_XY = (20.0, 0.0)
"""Where an absent opponent stands: far outside the pitch."""
_OPP_COL = _PROPRIO + HISTORY * (4 + 4)
NORM_STD_FLOOR = (
    ("actor", _OPP_COL, _OPP_COL + HISTORY * 6, 1.0),
    ("critic", 339, 363, 1.0),
    ("critic", 364, 365, 1.0),
)
"""(network, start, stop, floor) on the obs normalizer's std for the inputs that are
constant without an opponent (actor: opponent point; critic: the same, opp_lin_vel,
opp_gravity, and "theirs" of possession). Without it their running std goes to 0 and
the normalizer multiplies them by 100 when the opponent first appears. 1.0 = the size
of the actor's std in v2, where the opponent was always there (0.6-1.4).
tests/test_match.py checks the columns."""

# Limits against simulation blow-ups (A37). One bad physics step in v5 put ~1e7 rad/s
# into the running obs normalizer, which then never recovered (notes/MS.md).
OBS_LIMITS = {
    "torso_ang_vel": 50.0, "joint_vel": 250.0, "joint_pos": 10.0,
    "base_lin_vel": 10.0, "opp_lin_vel": 10.0,
    "ball_pos_b": 20.0, "ball_lin_vel_b": 200.0, "ball_ang_vel_b": 1500.0,
    "field_pose": 20.0, "goals": 20.0, "opponent": 20.0, "foot_height": 5.0,
}
"""Observation term -> clip to +-limit (SI units), in every group that has the term.
The last row is set from the pitch, not measured: every distance on it is well under
20 m. v6 ran without that row and lost its position, goal and opponent inputs.
For the others: about twice the largest value in normal play (27.5, 138, 4.3, 4.5, 5.4, 8.1, 108, 798;
model_3500, 1024 envs x 6600 steps at six noise levels), so real motion is untouched."""
REWARD_LIMIT = 50.0
"""Per-step reward clamp for PPO. Normal play: -26.8 to +20.0 (same data)."""

NCONMAX = 140
"""mjlab's G1 cfg sets 70 contacts per world for one robot; two robots + goals."""

KICKOFF_EVENTS = ("reset_base", "reset_robot_joints", "reset_opp_base", "reset_opp_joints",
                  "reset_ball", "face_ball_robot", "face_ball_opp", "park_opp")
"""Reset events that make a kickoff, in order; re-run by the referee mid-episode."""
RESPAWN_EVENTS = ("reset_opp_base", "reset_opp_joints", "face_ball_opp")
LEARNER_RESPAWN_EVENTS = ("reset_base", "reset_robot_joints", "face_ball_robot")

Opponent = Literal["rule_bot", "zero", "self"]

# Self-play (A38).
ACTION_STD_MIN = 0.2
"""Floor on each joint's action std. v5 shrank to 0.08 and stopped improving; at a
0.2 floor model_3500 keeps 94% of its goals alone (9.5 vs 10.1 per 20 s, notes/MS.md)."""
_SENSORS = ("foot_ball_contact", "feet_ground_contact", "foot_height_scan", "self_collision")
_ACTION = "joint_pos"
_SWAP = {"robot": OPP, TEACH: OPP_SKILL, POSSESSION: POSSESSION_P2, _ACTION: OPP_ACTION,
         **{s: f"opp_{s}" for s in _SENSORS}}
SWAP = {**_SWAP, **{v: k for k, v in _SWAP.items()}}
"""Player one's name for a thing <-> player two's."""
_ROBOT_DOMAIN = ("push_robot", "foot_friction", "foot_solref", "base_com", "encoder_bias",
                 "foot_ball_dampratio")
"""Randomization events of one robot, repeated for the second one."""
POSE_RUNNING_THRESHOLD = 1.0
"""The pose term's running tolerances for every command (1.5 or 8 m/s). mjlab's 1.5 is
exactly the dribble command, so rounding picked walking or running per direction."""
_WORLD_FRAME_TERMS = {"command": -1.0, "heading": -1.0,
                      "foot_contact_forces": (-1.0, -1.0, 1.0) * 2}
"""Critic terms in world axes -> scale for player two, who sees the pitch rotated by pi
(x and y flip, z does not; forces are 3 per foot). tests/test_self_play.py checks every term."""


def _offset(r: tuple[float, float], home: float) -> tuple[float, float]:
    """World range -> offset range from ``home`` (reset_root_state_uniform adds
    the pose range to the default root position)."""
    return (r[0] - home, r[1] - home)


def _foot_ball_sensor(name: str, entity: str, decimation: int) -> ContactSensorCfg:
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(mode="geom", pattern=FOOT_BALL_HULLS, entity=entity),
        secondary=ContactMatch(mode="geom", pattern=BALL_GEOM_NAME, entity=BALL_BODY_NAME),
        fields=("found", "force"), reduce="maxforce", num_slots=1, history_length=decimation,
    )


def _spec_fn(spec) -> None:
    foot_ball_contacts("robot")(spec)
    foot_ball_contacts(OPP)(spec)
    add_arena(spec)
    # qpos0 (MuJoCo's reference pose, used before the first reset) is the root
    # body pos: without this both robots start inside each other at the origin
    # (193 contacts, over nconmax). The keyframe already has them at home.
    for name, sign in (("robot", -1), (OPP, +1)):
        body = spec.body(f"{name}/{ROOT_BODY}")
        body.pos = [sign * HOME_X, body.pos[1], body.pos[2]]


def _game_terms(attack_sign: int, robot: str, other: str, history: int) -> dict:
    r, o = SceneEntityCfg(robot), SceneEntityCfg(other)
    return {
        "field_pose": T(mdp.field_pose, {"attack_sign": attack_sign, "robot_cfg": r},
                        history=history),
        "goals": T(mdp.goals_yaw, {"attack_sign": attack_sign, "goal_line_x": GOAL_LINE_X,
                                   "robot_cfg": r}, history=history),
        "opponent": T(mdp.when_present, {
            "event_name": OPP_PRESENCE, "func": mdp.opponent_yaw,
            "robot_cfg": r, "other_cfg": o}, history=history),
    }


def _skill_input(robot: str, selector: str, action_name: str | None):
    """The frozen skills' actor layout for ``robot``, with the selector's command
    history in the ``command`` slot (same position and width as in training)."""
    g = actor_group(command_name=selector, ball=ball_cfg(),
                    torso_ang_vel_sensor=f"{robot}/{TORSO_ANG_VEL_SENSOR}",
                    torso_upvector_sensor=f"{robot}/{TORSO_UPVECTOR_SENSOR}",
                    robot=robot, action_name=action_name, corrupt=False)
    g.terms["command"] = T(mdp.selector_command_history, {"command_name": selector})
    return g


def match_env_cfg(play: bool = False, opponent: Opponent = "rule_bot",
                  dribble_ckpt: Path | str = DRIBBLE_CKPT,
                  shoot_ckpt: Path | str = SHOOT_CKPT) -> ManagerBasedRlEnvCfg:
    for p in (dribble_ckpt, shoot_ckpt):
        if not Path(p).is_file():
            raise FileNotFoundError(f"frozen skill checkpoint {p}")
    cfg = joga_base_env_cfg(TEACH, EPISODE_LENGTH_S)
    ball = ball_cfg()
    ckpts = {"dribble_ckpt": str(dribble_ckpt), "shoot_ckpt": str(shoot_ckpt)}

    # Scene.
    cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane", env_spacing=0.0)
    cfg.scene.env_spacing = 0.0
    cfg.scene.entities[OPP] = joga_g1_robot_cfg()
    for name, sign in (("robot", -1), (OPP, +1)):
        ent = cfg.scene.entities[name]  # the keyframe is a shared mjlab constant: copy it
        ent.init_state = replace(ent.init_state, pos=(sign * HOME_X, 0.0, ent.init_state.pos[2]))
    cfg.scene.spec_fn = _spec_fn
    cfg.scene.sensors = cfg.scene.sensors + (
        _foot_ball_sensor("foot_ball_contact", "robot", cfg.decimation),
        _foot_ball_sensor("opp_foot_ball_contact", OPP, cfg.decimation),
    )
    cfg.sim.nconmax = NCONMAX

    # Actions: the opponent's term is driven from inside the env.
    stock = cfg.actions["joint_pos"]
    driver = (mdp.RuleBotDriverCfg(**ckpts, obs_group="opp_in", selector=OPP_SKILL,
                                    presence=OPP_PRESENCE)
              if opponent == "rule_bot" else ZeroDriverCfg())
    cfg.actions[OPP_ACTION] = DrivenJointPositionActionCfg(
        entity_name=OPP, actuator_names=stock.actuator_names, scale=stock.scale,
        use_default_offset=stock.use_default_offset, no_load_speed=G1_NO_LOAD_SPEED,
        driver=driver)

    # Commands.
    sel = {"ball_name": BALL_BODY_NAME, "goal_line_x": GOAL_LINE_X, "history": HISTORY,
           "shoot_dist": SHOOT_DIST}
    cfg.commands = {
        TEACH: mdp.SkillSelectorCfg(robot_name="robot", attack_sign=+1,
                                    foot_ball_sensor="foot_ball_contact", debug_vis=True, **sel),
        OPP_SKILL: mdp.SkillSelectorCfg(robot_name=OPP, attack_sign=-1,
                                        foot_ball_sensor="opp_foot_ball_contact",
                                        aim_y=OPP_AIM_Y,
                                        dribble_speed_range=OPP_DRIBBLE_SPEED_RANGE,
                                        debug_vis=True, **sel),
        POSSESSION: mdp.PossessionCfg(ball_name=BALL_BODY_NAME, radius=POSSESSION_RADIUS),
    }

    # Observations. Order matters: teacher_in before teacher (TeacherAction).
    critic = cfg.observations["critic"]
    critic.terms.update(_game_terms(+1, "robot", OPP, HISTORY))
    critic.terms.update({
        "opp_lin_vel": T(mdp.when_present, {
            "event_name": OPP_PRESENCE, "func": envs_mdp.base_lin_vel,
            "asset_cfg": SceneEntityCfg(OPP)}),
        "opp_gravity": T(mdp.when_present, {
            "event_name": OPP_PRESENCE, "func": envs_mdp.projected_gravity,
            "asset_cfg": SceneEntityCfg(OPP)}),
        "possession": T(envs_mdp.generated_commands, {"command_name": POSSESSION}),
    })
    cfg.observations = {
        "actor": grp({
            **proprio_terms(f"robot/{TORSO_ANG_VEL_SENSOR}", f"robot/{TORSO_UPVECTOR_SENSOR}",
                            noisy=True),
            **_game_terms(+1, "robot", OPP, HISTORY),
            **ball_state_terms(ball, history=HISTORY),
        }, corrupt=True),
        "critic": critic,
        "teacher_in": _skill_input("robot", TEACH, None),
        "opp_in": _skill_input(OPP, OPP_SKILL, OPP_ACTION),
        "teacher": grp({"action_gate": ObservationTermCfg(
            func=mdp.TeacherAction,
            params={**ckpts, "obs_group": "teacher_in", "selector": TEACH,
                    "gate": {"robot": "robot", "ball": BALL_BODY_NAME, **GATE}})}),
    }

    for group in cfg.observations.values():
        for name, limit in OBS_LIMITS.items():
            if name in group.terms:
                group.terms[name].clip = (-limit, limit)

    # Rewards.
    dt = cfg.decimation * cfg.sim.mujoco.timestep
    goal_kw = {"goal_line_x": GOAL_LINE_X, "goal_width": GOAL_WIDTH, "goal_height": GOAL_HEIGHT,
               "ball_radius": BALL_RADIUS, "ball_cfg": ball}
    out_kw = {**goal_kw, "touch_line_y": FIELD_WIDTH / 2}
    cfg.rewards["feet_too_close"] = RewardTermCfg(
        func=core_mdp.feet_too_close, weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)})
    for name, w in REGULARIZER_WEIGHTS.items():
        cfg.rewards[name].weight = w
    cfg.rewards.update({
        "goal_for": RewardTermCfg(func=mdp.goal, weight=GOAL_REWARD / dt,
                                  params={"side": +1, **goal_kw}),
        "goal_against": RewardTermCfg(func=mdp.goal, weight=-GOAL_REWARD / dt,
                                      params={"side": -1, **goal_kw}),
        "fell": RewardTermCfg(func=mdp.termination, weight=-FALL_PENALTY / dt,
                              params={"term_name": "fell_over"}),
        "ball_out": RewardTermCfg(func=mdp.put_ball_out, weight=-OUT_PENALTY / dt,
                                  params={"command_name": POSSESSION, **out_kw}),
        "possession": RewardTermCfg(func=mdp.possession,
                                    weight=POSSESSION_EPISODE_TOTAL / EPISODE_LENGTH_S,
                                    params={"command_name": POSSESSION}),
        "approach": RewardTermCfg(func=mdp.ApproachBallPotential, weight=1.0 / dt, params={
            "command_name": POSSESSION, "scale": APPROACH_SCALE,
            "gamma": GAMMA, "ball_cfg": ball,
            "robot_cfg": SceneEntityCfg("robot")}),
    })
    _check_rewards(cfg)

    # Events: kickoff. reset_base / reset_robot_joints (learner) come from the base.
    yaw = (-math.pi, math.pi)
    cfg.events["reset_base"].params["pose_range"] = {
        "x": _offset(LEARNER_X_RANGE, -HOME_X), "y": ROBOT_Y_RANGE, "yaw": yaw}
    cfg.events["reset_base"].params["velocity_range"] = {}
    cfg.events["reset_opp_base"] = EventTermCfg(
        func=envs_mdp.reset_root_state_uniform, mode="reset", params={
            "pose_range": {"x": _offset((-LEARNER_X_RANGE[1], -LEARNER_X_RANGE[0]), HOME_X),
                           "y": ROBOT_Y_RANGE,
                           "yaw": yaw},
            "velocity_range": {}, "asset_cfg": SceneEntityCfg(OPP)})
    stock_joints = cfg.events["reset_robot_joints"]
    cfg.events["reset_opp_joints"] = replace(stock_joints, params={
        **stock_joints.params, "asset_cfg": SceneEntityCfg(OPP, joint_names=(".*",))})
    cfg.events["reset_ball"] = EventTermCfg(
        func=mdp.reset_ball_uniform, mode="reset", params={
            "x_range": BALL_X_RANGE, "y_range": BALL_Y_RANGE, "spawn_z": BALL_SPAWN_Z,
            "ball_cfg": ball})
    for name in ("robot", OPP):  # after both resets (dict order)
        cfg.events[f"face_ball_{name}"] = EventTermCfg(func=mdp.face_ball, mode="reset", params={
            "yaw_noise": KICKOFF_YAW_NOISE, "robot_cfg": SceneEntityCfg(name),
            "ball_cfg": ball_cfg()})
    cfg.events[OPP_PRESENCE] = EventTermCfg(
        func=mdp.OpponentPresence, mode="reset", params={"prob": 1.0})
    cfg.events["park_opp"] = EventTermCfg(func=mdp.park_absent, mode="reset", params={
        "event_name": OPP_PRESENCE, "park_xy": PARK_XY, "robot_cfg": SceneEntityCfg(OPP)})

    # Restarts inside the episode (after the kickoff events it re-runs).
    kickoff = tuple(n for n in cfg.events if cfg.events[n].mode == "reset"
                    and n in KICKOFF_EVENTS)
    assert kickoff == KICKOFF_EVENTS, kickoff
    cfg.events["referee"] = EventTermCfg(func=mdp.Referee, mode="step", params={
        "goal_kw": goal_kw,
        "out_kw": out_kw,
        "free_kick": mdp.FreeKick(
            **FREE_KICK, spawn_z=BALL_SPAWN_Z, actions={"robot": _ACTION, OPP: OPP_ACTION},
            events={"robot": LEARNER_RESPAWN_EVENTS[:2], OPP: RESPAWN_EVENTS[:2]}),
        "fall_angle": FALL_ANGLE, "opp": OPP, "learner": "robot", "ball": BALL_BODY_NAME,
        "kickoff": KICKOFF_EVENTS,
        "players": {OPP: mdp.Respawn(RESPAWN_EVENTS, OPP_SKILL, OPP_ACTION, ("opp_in",))},
        "selectors": (TEACH, OPP_SKILL), "possession": (POSSESSION,), "approach": "approach",
        "clearance": RESPAWN_CLEARANCE, "tries": RESPAWN_TRIES,
        "presence": OPP_PRESENCE})

    # Terminations: only the learner falling (terminal) and the time limit.
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["fell_over"].params["limit_angle"] = FALL_ANGLE
    assert set(cfg.terminations) == {"fell_over", "time_out"}, sorted(cfg.terminations)

    cfg.curriculum = {"opp_presence": CurriculumTermCfg(func=mdp.presence_ramp, params={
        "event_name": OPP_PRESENCE, "start_iter": OPP_PHASE_IN[0], "end_iter": OPP_PHASE_IN[1],
        "steps_per_iteration": joga_agent_cfg("_").num_steps_per_env})}
    if opponent == "self":
        _two_learners(cfg)
    if play:
        play_overrides(cfg)
        for name in _ROBOT_DOMAIN:
            cfg.events.pop(f"opp_{name}", None)
        cfg.episode_length_s = EPISODE_LENGTH_S
        cfg.viewer = ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, **PLAY_CAMERA)
    return cfg


def _two_learners(cfg: ManagerBasedRlEnvCfg) -> None:
    """Turn the match into self-play: the opponent becomes a second learner with the
    same observations, rewards and randomization as the first, mirrored. A fall
    costs its penalty and respawns that robot, and play goes on; the episode ends at the
    time limit. No teacher and no solo phase: training resumes from a student that
    already plays alone (A38)."""
    stock = cfg.actions[_ACTION]
    cfg.actions[OPP_ACTION] = replace(stock, entity_name=OPP)

    # Both selectors alike (they only feed the pose gate and the critic here).
    cfg.commands[OPP_SKILL] = replace(
        cfg.commands[TEACH], robot_name=OPP, attack_sign=-1,
        foot_ball_sensor=SWAP["foot_ball_contact"])
    cfg.commands[POSSESSION_P2] = replace(
        cfg.commands[POSSESSION], robot_name=OPP, other_name="robot",
        my_sensor=SWAP["foot_ball_contact"], their_sensor="foot_ball_contact")

    # The second robot's own copies of the regularizers' sensors.
    sensors = {s.name: s for s in cfg.scene.sensors}
    for name in _SENSORS:
        if SWAP[name] in sensors:
            continue
        s = replace(deepcopy(sensors[name]), name=SWAP[name])
        if isinstance(s, ContactSensorCfg):
            s.primary = replace(s.primary, entity=OPP)
            if s.secondary is not None and s.secondary.entity == "robot":
                s.secondary = replace(s.secondary, entity=OPP)
        else:
            s.frame = tuple(replace(f, entity=OPP) for f in s.frame)
        cfg.scene.sensors += (s,)

    # One robot's actions, not the whole action vector.
    for g in ("actor", "critic"):
        cfg.observations[g].terms["actions"].params = {"action_name": _ACTION}
    cfg.rewards["action_rate_l2"] = replace(
        cfg.rewards["action_rate_l2"], func=core_mdp.action_rate_l2,
        params={"action_name": _ACTION})
    cfg.rewards["fell"] = replace(cfg.rewards["fell"], func=envs_mdp.bad_orientation, params={
        "limit_angle": FALL_ANGLE, "asset_cfg": SceneEntityCfg("robot")})
    cfg.rewards["pose"].params["running_threshold"] = POSE_RUNNING_THRESHOLD
    del cfg.terminations["fell_over"]

    groups = {g: cfg.observations[g] for g in ("actor", "critic")}
    for g, group in tuple(groups.items()):
        groups[g + P2] = replace(group, terms={
            n: mirror_term(t, SWAP) for n, t in group.terms.items()})
    for n, scale in _WORLD_FRAME_TERMS.items():
        groups["critic" + P2].terms[n].scale = scale
    cfg.observations = groups

    events = {}
    for name, term in cfg.events.items():
        if name == "referee":  # player two's rewards read the state the referee changes
            events[PLAYER_TWO] = EventTermCfg(func=PlayerTwo, mode="step", params={
                "rewards": {n: mirror_term(t, SWAP) for n, t in cfg.rewards.items()}})
            term.params["players"] = {
                "robot": mdp.Respawn(LEARNER_RESPAWN_EVENTS, TEACH, _ACTION,
                                     ("actor", "critic")),
                OPP: mdp.Respawn(RESPAWN_EVENTS, OPP_SKILL, OPP_ACTION,
                                 ("actor" + P2, "critic" + P2))}
            term.params["possession"] = (POSSESSION, POSSESSION_P2)
        events[name] = term
        if name in _ROBOT_DOMAIN:
            events[f"opp_{name}"] = mirror_term(term, SWAP)
    events["opp_foot_ball_dampratio"].params["pair_names"] = foot_ball_pair_names(OPP)
    cfg.events = events
    cfg.curriculum = {}


def self_play_agent_cfg(experiment_name: str = "joga_match"):
    """The match agent without the teacher and warm start, with an action-std floor.
    Same experiment folder as the match, so it can resume from its checkpoints."""
    cfg = match_agent_cfg(experiment_name, warm_start=False)
    cfg.algorithm.teacher_anneal_iters = 0
    cfg.algorithm.action_std_min = ACTION_STD_MIN
    return cfg


def match_agent_cfg(experiment_name: str = "joga_match", warm_start: bool = True):
    """Table I PPO (entropy bonus off) + the teacher term, the actor warm-started
    from dribble."""
    from joga.core.rl import TeacherPPOCfg
    cfg = joga_agent_cfg(experiment_name, teacher=TeacherPPOCfg(
        teacher_coef=TEACHER_COEF, teacher_anneal_iters=TEACHER_ANNEAL_ITERS,
        init_actor=str(DRIBBLE_CKPT) if warm_start else "",
        init_actor_columns=WARM_START_COLUMNS if warm_start else (),
        norm_std_floor=NORM_STD_FLOOR, reward_limit=REWARD_LIMIT))
    cfg.algorithm.entropy_coef = ENTROPY_COEF
    cfg.algorithm.gamma = GAMMA
    return cfg


REWARD_WEIGHTS = {**REGULARIZER_WEIGHTS, "goal_for": None, "goal_against": None,
                  "fell": None, "ball_out": None, "possession": None, "approach": None}
"""The reward set (event weights depend on dt and are checked by name only)."""


def _check_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    assert set(cfg.rewards) == set(REWARD_WEIGHTS), f"reward set drifted: {sorted(cfg.rewards)}"
    for n, w in REGULARIZER_WEIGHTS.items():
        assert cfg.rewards[n].weight == w, n
