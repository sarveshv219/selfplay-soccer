"""Joga strike tasks: kick the ball at a commanded world-frame velocity.

One factory for shooting and passing (Table II: the only difference is
delta_z, 0 shoots and 0.2 passes). Built on the shared skill scaffold
(``joga.tasks._base``); this file adds:

- command:   one v_cmd per episode, direction within +-45 deg of the robot
             heading, plus the strike detector (I_pre, I_win).
- sensors:   foot-hull-ball (strike detector), arm-ball and leg-ball contact.
- rewards:   the 19 Table II pass/shoot terms; ``_check_rewards`` pins them.
- resets:    standing (default pose, ball at rest ahead), and with
             ``bank_fraction`` > 0 that fraction of episodes starts from the
             dribble state bank instead (ASSUMPTIONS A30).
- terminations: the base ones, plus a time-out 2 s after the strike.
- curricula: ball-in-zone weight and commanded speed (Table IV, shooting rows).

Every strike-specific number is in this file (one config per skill).
"""

from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.curriculums import reward_curriculum
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from joga.assets import BALL_BODY_NAME, BALL_GEOM_NAME, FOOT_BALL_HULLS
from joga.core import mdp as core_mdp
from joga.core.rl import joga_agent_cfg
from joga.tasks._base import ball_cfg, joga_base_env_cfg, play_overrides
from joga.tasks.strike import mdp
from joga.tasks.strike.mdp import SpeedStage
from joga.tasks.strike.state_bank import DEFAULT_BANK

__all__ = ["REWARD_WEIGHTS", "strike_env_cfg"]

COMMAND = "ball_vel"
EPISODE_LENGTH_S = 6.0
"""Not in the paper (ASSUMPTIONS A29)."""
AFTER_STRIKE_S = 2.0
"""The episode ends this long after the strike (ASSUMPTIONS A29)."""

DELTA_Z = {"shoot": 0.0, "pass": 0.2}

BALL_AHEAD_RANGE = (0.3, 0.8)
BALL_LATERAL_RANGE = (-0.2, 0.2)
"""Standing reset: ball at rest this far ahead / left of the pelvis (ASSUMPTIONS A26)."""

BANK_FRACTION = 0.5
"""Share of episodes reset from the dribble state bank in the -Dsc task (A30)."""
PLAY_BANK_FRACTION = 1.0
"""Play build of the -Dsc task: every episode starts mid-dribble, to watch
shoot-from-dribble (standing starts: play Joga-Shoot with the same checkpoint)."""

SPEED_STAGES: dict[str, list[SpeedStage]] = {
    "shoot": [
        {"iteration": 0, "speed": (1.5, 2.5)},
        {"iteration": 2_000, "speed": (2.0, 3.0)},
        {"iteration": 4_000, "speed": (2.5, 4.0)},
        {"iteration": 6_000, "speed": (3.0, 5.0)},
        {"iteration": 8_000, "speed": (3.0, 6.0)},
        {"iteration": 10_000, "speed": (4.0, 8.0)},
        {"iteration": 12_000, "speed": (5.0, 10.0)},
        {"iteration": 14_000, "speed": (6.0, 12.0)},
    ],
    "pass": [
        {"iteration": 0, "speed": (1.5, 2.5)},
        {"iteration": 2_000, "speed": (2.0, 3.0)},
        {"iteration": 4_000, "speed": (2.5, 4.0)},
        {"iteration": 6_000, "speed": (3.0, 5.0)},
    ],
}

ZONE_WEIGHT_STAGES = [  # Table IV, both skills: iteration -> ball-in-zone weight.
    (0, 1.5),
    (400, 1.0),
    (1_200, 0.5),
]

REWARD_WEIGHTS = {
    # Table II, passing/shooting column: name -> weight (ball_in_strike_zone at
    # its iteration-0 curriculum value).
    "ball_exit_velocity": 15.0,
    "ball_in_strike_zone": 1.5,
    "face_ball": 1.0,
    "stay_still": 2.0,
    "upright": 1.0,
    "pose": 1.0,
    "foot_clearance": -2.0,
    "flat_orientation": -1.5,
    "dof_pos_limits": -1.0,
    "self_collisions": -1.0,
    "arm_ball_contact": -1.0,
    "leg_ball_contact": -1.0,
    "foot_swing_height": -0.25,
    "time_to_kick": -0.25,
    "foot_slip": -0.1,
    "action_rate_l2": -0.1,
    "body_ang_vel": -0.05,
    "angular_momentum": -0.02,
    "soft_landing": -1e-5,
}

CONTACT_FORCE = 5.0
"""Arm/leg-ball and foot-ball contact threshold (N), Table II."""

_SIDES = ("left", "right")
_ARM_BODIES = tuple(f"{s}_{b}_link" for s in _SIDES
                    for b in ("shoulder_yaw", "elbow", "wrist_pitch", "wrist_yaw"))
"""Every arm body with a collision geom."""
_LEG_BODIES = tuple(f"{s}_{b}_link" for s in _SIDES for b in ("hip_yaw", "knee"))
"""Thigh (hip_yaw_link) and shin + knee brace (knee_link). The feet are the
striking surface and are excluded (PLAN.md M4)."""


def _ball_contact_sensor(name: str, primary: ContactMatch, decimation: int) -> ContactSensorCfg:
    return ContactSensorCfg(
        name=name, primary=primary,
        secondary=ContactMatch(mode="geom", pattern=BALL_GEOM_NAME, entity=BALL_BODY_NAME),
        fields=("found", "force"), reduce="maxforce", num_slots=1,
        history_length=decimation,
    )


def strike_env_cfg(play: bool = False, skill: str = "shoot", bank_fraction: float = 0.0,
                   bank_path: Path | str = DEFAULT_BANK) -> ManagerBasedRlEnvCfg:
    if bank_fraction > 0 and not Path(bank_path).is_file():
        raise FileNotFoundError(f"state bank {bank_path} (run joga-collect-bank)")
    cfg = joga_base_env_cfg(COMMAND, EPISODE_LENGTH_S)
    ball = ball_cfg()
    stages = SPEED_STAGES[skill]

    # Sensors.
    cfg.scene.sensors = cfg.scene.sensors + (
        _ball_contact_sensor("foot_ball_contact", ContactMatch(
            mode="geom", pattern=FOOT_BALL_HULLS, entity="robot"), cfg.decimation),
        _ball_contact_sensor("arm_ball_contact", ContactMatch(
            mode="body", pattern=_ARM_BODIES, entity="robot"), cfg.decimation),
        _ball_contact_sensor("leg_ball_contact", ContactMatch(
            mode="body", pattern=_LEG_BODIES, entity="robot"), cfg.decimation),
    )

    # Command.
    cfg.commands = {COMMAND: mdp.StrikeCommandCfg(
        ball_name=BALL_BODY_NAME, speed_range=stages[0]["speed"],
        foot_ball_sensor="foot_ball_contact", contact_force=CONTACT_FORCE, debug_vis=True,
    )}

    # Rewards: Joga's strike terms on top of the reused regularizers.
    cmd = {"command_name": COMMAND}
    cfg.rewards.update({
        "ball_exit_velocity": RewardTermCfg(func=mdp.ball_exit_velocity, weight=0.0, params={
            **cmd, "delta_z": DELTA_Z[skill], "ball_cfg": ball}),
        "ball_in_strike_zone": RewardTermCfg(func=mdp.ball_in_strike_zone, weight=0.0,
                                             params={**cmd, "ball_cfg": ball}),
        "face_ball": RewardTermCfg(func=mdp.face_ball_pre, weight=0.0,
                                   params={**cmd, "ball_cfg": ball}),
        "stay_still": RewardTermCfg(func=mdp.stay_still_after_kick, weight=0.0, params=cmd),
        "flat_orientation": RewardTermCfg(func=envs_mdp.flat_orientation_l2, weight=0.0),
        "arm_ball_contact": RewardTermCfg(func=mdp.ball_contact_count, weight=0.0, params={
            "sensor_name": "arm_ball_contact", "force_threshold": CONTACT_FORCE}),
        "leg_ball_contact": RewardTermCfg(func=mdp.ball_contact_count, weight=0.0, params={
            "sensor_name": "leg_ball_contact", "force_threshold": CONTACT_FORCE}),
        "time_to_kick": RewardTermCfg(func=mdp.time_to_kick, weight=0.0, params=cmd),
    })
    for name, weight in REWARD_WEIGHTS.items():
        cfg.rewards[name].weight = weight
    _check_rewards(cfg)

    # Events: the resets run in dict order (base, joints, ball, then the bank).
    cfg.events["reset_ball"] = EventTermCfg(
        func=core_mdp.reset_ball_ahead, mode="reset",
        params={"distance_range": BALL_AHEAD_RANGE, "lateral_range": BALL_LATERAL_RANGE,
                "ball_cfg": ball})
    if bank_fraction > 0:
        cfg.events["reset_from_bank"] = EventTermCfg(
            func=mdp.reset_from_bank, mode="reset",
            params={"bank_path": str(bank_path),
                    "fraction": PLAY_BANK_FRACTION if play else bank_fraction,
                    "ball_cfg": ball})

    # Terminations.
    cfg.terminations["after_strike"] = TerminationTermCfg(
        func=mdp.after_strike, time_out=True, params={**cmd, "duration_s": AFTER_STRIKE_S})

    # Curricula.
    steps_per_iteration = joga_agent_cfg("_").num_steps_per_env
    cfg.curriculum = {
        "command_speed": CurriculumTermCfg(func=mdp.command_speed, params={
            **cmd, "stages": stages, "steps_per_iteration": steps_per_iteration}),
        "zone_weight": CurriculumTermCfg(func=reward_curriculum, params={
            "reward_name": "ball_in_strike_zone",
            "stages": [{"step": it * steps_per_iteration, "weight": w}
                       for it, w in ZONE_WEIGHT_STAGES]}),
    }

    if play:
        _play_overrides(cfg, stages)
    return cfg


def _check_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    """The reward set is exactly Table II's passing/shooting column."""
    got = {n: t.weight for n, t in cfg.rewards.items()}
    assert got == REWARD_WEIGHTS, f"reward set drifted from Table II: {got}"


def _play_overrides(cfg: ManagerBasedRlEnvCfg, stages: list[SpeedStage]) -> None:
    """Runs last: the shared play build, the final speed stage, and finite
    episodes so the robot keeps getting new balls to kick."""
    play_overrides(cfg)
    cfg.commands[COMMAND].speed_range = stages[-1]["speed"]
    cfg.episode_length_s = EPISODE_LENGTH_S
