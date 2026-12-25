"""Joga dribbling task: move the ball at a commanded world-frame velocity.

Built on the shared skill scaffold (``joga.tasks._base``: mjlab's G1 velocity
cfg with Joga's scene, clipped action, obs and Table III + V DR, PLAN.md D1).
Its sensors and 11 of the 16 Table II regularizers are Joga's, weight for
weight. This factory adds what dribbling changes:

- command:   world-frame ball velocity v_cmd (replaces the base twist).
- rewards:   the 16 Table II dribble terms; ``_check_rewards`` pins them.
- resets:    robot xy U[-0.5, 0.5]^2, yaw U[-pi, pi]; ball 0.4-1.0 m ahead.
- curriculum: command resampling interval (Table IV).

Every dribble-specific number is in this file (one config per skill).
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from joga.assets import BALL_BODY_NAME, FOOT_SITES
from joga.core import mdp
from joga.core.commands import BallVelocityCommandCfg
from joga.core.rl import joga_agent_cfg
from joga.tasks._base import ball_cfg, joga_base_env_cfg, play_overrides
from joga.tasks.dribble.mdp import ResampleStage, command_resample_interval

__all__ = ["dribble_env_cfg", "REWARD_WEIGHTS"]

COMMAND = "ball_vel"
EPISODE_LENGTH_S = 20.0
"""Not in the paper (ASSUMPTIONS A6)."""

# Command (ASSUMPTIONS A15): final distribution ||v_cmd|| ~ U[0, 2] m/s, 10% zero,
# direction uniform over 360 deg.
SPEED_RANGE = (0.0, 2.0)
STANDING_FRACTION = 0.1

RESAMPLE_STAGES: list[ResampleStage] = [
    {"iteration": 0, "interval_s": (7.0, 7.0)},
    {"iteration": 10_000, "interval_s": (5.0, 7.0)},
    {"iteration": 14_000, "interval_s": (3.0, 7.0)},
    {"iteration": 18_000, "interval_s": (2.0, 8.0)},
]

BALL_AHEAD_RANGE = (0.4, 1.0)
BALL_LOST_DIST = 3.0
"""Ball farther than this (m, horizontal) from the pelvis ends the episode
(ASSUMPTIONS)."""

ZONE_TARGET = (0.2, 0.0)

REWARD_WEIGHTS = {
    # Table II, dribbling column: name -> weight.
    "ball_in_zone": 1.5,
    "ball_vel_match": 2.0,
    "ball_vel_along_cmd": 1.5,
    "face_ball": 1.0,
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


def dribble_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = joga_base_env_cfg(COMMAND, EPISODE_LENGTH_S)
    ball = ball_cfg()

    # Command.
    cfg.commands = {COMMAND: BallVelocityCommandCfg(
        ball_name=BALL_BODY_NAME, resampling_time_range=RESAMPLE_STAGES[0]["interval_s"],
        speed_range=SPEED_RANGE, rel_standing_envs=STANDING_FRACTION, debug_vis=True,
    )}

    # Rewards: Joga's dribble terms on top of the reused regularizers.
    cfg.rewards.update({
        "ball_in_zone": RewardTermCfg(func=mdp.ball_in_zone, weight=0.0,
                                      params={"target": ZONE_TARGET, "ball_cfg": ball}),
        "ball_vel_match": RewardTermCfg(func=mdp.ball_vel_match, weight=0.0,
                                        params={"command_name": COMMAND, "ball_cfg": ball}),
        "ball_vel_along_cmd": RewardTermCfg(func=mdp.ball_vel_along_cmd, weight=0.0,
                                            params={"command_name": COMMAND, "ball_cfg": ball}),
        "face_ball": RewardTermCfg(func=mdp.face_ball, weight=0.0, params={"ball_cfg": ball}),
        "feet_too_close": RewardTermCfg(
            func=mdp.feet_too_close, weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)}),
    })
    for name, weight in REWARD_WEIGHTS.items():
        cfg.rewards[name].weight = weight
    _check_rewards(cfg)

    # Events: the ball reset must follow reset_base (dict order).
    cfg.events["reset_ball"] = EventTermCfg(
        func=mdp.reset_ball_ahead, mode="reset",
        params={"distance_range": BALL_AHEAD_RANGE, "ball_cfg": ball})

    # Terminations.
    cfg.terminations["ball_lost"] = TerminationTermCfg(
        func=mdp.ball_too_far, params={"max_dist": BALL_LOST_DIST, "ball_cfg": ball})

    # Curriculum.
    steps_per_iteration = joga_agent_cfg("_").num_steps_per_env
    cfg.curriculum = {
        "command_resample": CurriculumTermCfg(
            func=command_resample_interval,
            params={"command_name": COMMAND, "stages": RESAMPLE_STAGES,
                    "steps_per_iteration": steps_per_iteration}),
    }

    if play:
        _play_overrides(cfg)
    return cfg


def _check_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    """The reward set is exactly Table II's dribbling column."""
    got = {n: t.weight for n, t in cfg.rewards.items()}
    assert got == REWARD_WEIGHTS, f"reward set drifted from Table II: {got}"


def _play_overrides(cfg: ManagerBasedRlEnvCfg) -> None:
    """Runs last: the shared play build plus the final-stage command interval."""
    play_overrides(cfg)
    cfg.commands[COMMAND].resampling_time_range = RESAMPLE_STAGES[-1]["interval_s"]
