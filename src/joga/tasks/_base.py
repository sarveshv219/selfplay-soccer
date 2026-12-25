"""The scaffold every Joga skill env starts from (shared by the task packages).

Not a task: it registers nothing and names no skill (tests/test_layers.py).
It lives under ``tasks`` rather than ``core`` because it composes the assets
(robot, ball, contacts), which ``core`` may not import.

``joga_base_env_cfg`` builds, on top of mjlab's G1 velocity cfg (PLAN.md D1):

- scene:   Joga G1 (foot ball-hulls, torso IMU), FIFA ball, foot-ball pairs,
           50/50 flat / 0-1 cm noise terrain; the height-scan ray sensor goes.
- action:  torque-speed clipped joint positions (eqs. 9-10).
- obs:     ``joga.core.obs.joga_obs`` on the skill's command.
- rewards: the twist-tracking terms and air time removed; the reused mjlab
           regularizers gated on the skill's command.
- DR:      Table III (base) + Table V contact DR.

The skill then adds its command, rewards, resets, terminations and curricula,
and calls ``play_overrides`` last for play builds.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg

from joga.assets import (
    BALL_BODY_NAME,
    BALL_GEOM_NAME,
    FOOT_BALL_PAIR_NAMES,
    G1_NO_LOAD_SPEED,
    TORSO_ANG_VEL_SENSOR,
    TORSO_UPVECTOR_SENSOR,
    ball_entity_cfg,
    foot_ball_contacts,
    joga_g1_robot_cfg,
)
from joga.core.actions import ClippedJointPositionActionCfg
from joga.core.domain import contact_domain_events, strip_domain
from joga.core.obs import joga_obs
from joga.core.terrain import joga_terrain_cfg

__all__ = ["CCD_ITERATIONS", "SOLE_GEOMS", "ball_cfg", "joga_base_env_cfg", "play_overrides"]



def ball_cfg() -> SceneEntityCfg:
    """A fresh ball handle per use: mjlab resolves a SceneEntityCfg in place."""
    return SceneEntityCfg(BALL_BODY_NAME)

CCD_ITERATIONS = 50
"""MuJoCo's default; mjlab's G1 cfg sets 500. mujoco-warp sizes its EPA scratch
by ccd_iterations x nconmax x num_envs, which at 500 needs 2.87 GB for one
array at 4096 envs and OOMs the 8 GB card. Measured 2026-10-31 on CPU MuJoCo:
500 random robot/ball states on the noise tile, 4230 hfield/mesh contacts,
identical contact lists at 50 and 500 (notes/M2.md)."""

SOLE_GEOMS = tuple(f"{s}_foot{i}_collision" for s in ("left", "right") for i in range(1, 8))

_TWIST_REWARDS = ("track_linear_velocity", "track_angular_velocity", "air_time")


def joga_base_env_cfg(command_name: str, episode_length_s: float) -> ManagerBasedRlEnvCfg:
    """Scene, action, obs, regularizer gating and DR shared by every skill.
    The skill must add ``cfg.commands[command_name]``."""
    cfg = unitree_g1_rough_env_cfg(play=False)  # play overrides are ours, applied last
    cfg.episode_length_s = episode_length_s
    cfg.sim.mujoco.ccd_iterations = CCD_ITERATIONS

    # Scene.
    cfg.scene.terrain = joga_terrain_cfg()
    cfg.scene.entities = {"robot": joga_g1_robot_cfg(), BALL_BODY_NAME: ball_entity_cfg()}
    cfg.scene.spec_fn = foot_ball_contacts()
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name != "terrain_scan")

    # Action.
    stock = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = ClippedJointPositionActionCfg(
        entity_name=stock.entity_name, actuator_names=stock.actuator_names,
        scale=stock.scale, use_default_offset=stock.use_default_offset,
        no_load_speed=G1_NO_LOAD_SPEED,
    )

    # Observations.
    cfg.observations = joga_obs(
        command_name=command_name, ball=ball_cfg(),
        torso_ang_vel_sensor=f"robot/{TORSO_ANG_VEL_SENSOR}",
        torso_upvector_sensor=f"robot/{TORSO_UPVECTOR_SENSOR}",
        base_lin_vel_sensor="robot/imu_lin_vel",
        feet_contact_sensor="feet_ground_contact",
        foot_height_sensor="foot_height_scan",
    )

    # Rewards: drop the twist terms, point the reused gates at the skill command.
    for name in _TWIST_REWARDS:
        cfg.rewards.pop(name)
    for term in cfg.rewards.values():
        if "command_name" in term.params:
            term.params["command_name"] = command_name

    # Events: Table III robot DR stays from the base; Table V contact DR is added.
    cfg.events.pop("foot_friction")
    cfg.events.update(contact_domain_events(
        sole_geoms=SOLE_GEOMS, ball_name=BALL_BODY_NAME, ball_geom=BALL_GEOM_NAME,
        foot_ball_pairs=FOOT_BALL_PAIR_NAMES))
    return cfg


def play_overrides(cfg: ManagerBasedRlEnvCfg) -> None:
    """Shared part of every skill's play build: nominal physics, no curriculum,
    endless episodes, no terrain-bounds ending."""
    strip_domain(cfg)
    cfg.curriculum = {}
    cfg.episode_length_s = int(1e9)
    cfg.terminations.pop("out_of_terrain_bounds", None)
