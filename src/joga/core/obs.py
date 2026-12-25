"""Observation signal library, built the orcs way (orcs ``core/obs.py``,
``tasks/uolm/observation_cfgs.py``).

- ``T`` / ``grp``: one term / one group with NaN sanitizing per term.
- Term bundles (atoms) are defined once and composed into groups. A different
  ball modality swaps ONE atom; groups, rewards and terminations stay put.
  That is the seam where milestone MP replaces ``ball_state_terms`` with the
  camera-frame perceived ball (PLAN.md D5).
- ``joga_obs`` is the one layout every skill uses: the actor obs space is
  identical across skills (paper A.1), which a distillation student needs.

Group names follow mjlab (``actor`` / ``critic``), not orcs' ``policy``, so
mjlab's default runner ``obs_groups`` apply unchanged.

Actor (paper): torso angular velocity, projected gravity, joint pos/vel
relative to default, previous action, v_cmd (2), world heading, ball;
3-step history. Critic: the same without noise (true joint pos) with the same
history, plus privileged terms without history: base linear velocity, foot
heights, foot contacts, air times, contact forces, ball state incl. spin.
"""

from __future__ import annotations

from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from joga.core import mdp

__all__ = [
    "HISTORY", "T", "grp", "proprio_terms", "command_terms", "ball_state_terms",
    "ball_state_priv_terms", "privileged_robot_terms", "actor_group", "critic_group",
    "joga_obs",
]

HISTORY = 3
"""Actor (and critic mirror) history length, paper A.1."""

# Proprio noise: mjlab's G1 velocity levels. Table III lists no observation
# noise; the paper's critic is "without noise", so the actor has some.
# ASSUMPTIONS.md.
_NOISE = {
    "torso_ang_vel": Unoise(n_min=-0.2, n_max=0.2),
    "projected_gravity": Unoise(n_min=-0.05, n_max=0.05),
    "joint_pos": Unoise(n_min=-0.01, n_max=0.01),
    "joint_vel": Unoise(n_min=-1.5, n_max=1.5),
}


def T(func, params: dict | None = None, *, noise=None, history: int = 0) -> ObservationTermCfg:
    """One observation term; ``params=None`` means the term takes none."""
    return ObservationTermCfg(func=func, params=params or {}, noise=noise,
                              history_length=history)


def grp(terms: dict, *, concat: bool = True, corrupt: bool = False) -> ObservationGroupCfg:
    """Uniform group: NaN-sanitized per term; history is set per term."""
    return ObservationGroupCfg(
        terms=terms, concatenate_terms=concat,
        enable_corruption=corrupt, nan_policy="sanitize", nan_check_per_term=True,
    )


# ---------------------------------------------------------------------------
# Atoms
# ---------------------------------------------------------------------------

def _entity(robot: str) -> dict:
    """``{"asset_cfg": ...}`` for a non-default robot entity, else nothing, so
    single-robot tasks keep their exact term params."""
    return {} if robot == "robot" else {"asset_cfg": SceneEntityCfg(robot)}


def proprio_terms(torso_ang_vel_sensor: str, torso_upvector_sensor: str, *,
                  noisy: bool, history: int = HISTORY, robot: str = "robot",
                  action_name: str | None = None) -> dict:
    """Robot self-state. ``noisy=True`` is the actor version (noise, biased
    encoders); ``False`` the critic mirror (clean, true joint positions).
    ``robot`` / ``action_name`` select another entity and its action term (the
    1v1 opponent); ``action_name=None`` is the whole action vector, which in a
    single-robot env is the one joint-position term."""
    n = _NOISE if noisy else {}
    act = {} if action_name is None else {"action_name": action_name}
    return {
        "torso_ang_vel": T(envs_mdp.builtin_sensor, {"sensor_name": torso_ang_vel_sensor},
                           noise=n.get("torso_ang_vel"), history=history),
        "projected_gravity": T(envs_mdp.projected_gravity_from_sensor,
                               {"sensor_name": torso_upvector_sensor},
                               noise=n.get("projected_gravity"), history=history),
        "joint_pos": T(envs_mdp.joint_pos_rel, {"biased": noisy, **_entity(robot)},
                       noise=n.get("joint_pos"), history=history),
        "joint_vel": T(envs_mdp.joint_vel_rel, _entity(robot) or None,
                       noise=n.get("joint_vel"), history=history),
        "actions": T(envs_mdp.last_action, act or None, history=history),
    }


def _robot(robot: str) -> dict:
    return {} if robot == "robot" else {"robot_cfg": SceneEntityCfg(robot)}


def command_terms(command_name: str, *, history: int = HISTORY, robot: str = "robot") -> dict:
    """v_cmd (world xy) and the robot's world heading, which makes it usable."""
    return {
        "command": T(mdp.command_xy, {"command_name": command_name}, history=history),
        "heading": T(mdp.heading_cos_sin, _robot(robot) or None, history=history),
    }


def ball_state_terms(ball: SceneEntityCfg, *, history: int = 0, robot: str = "robot") -> dict:
    """Actor ball atom (D5, privileged for now): pelvis-frame position and
    linear velocity -> 6 dims per step. Ground truth, no noise, no visibility
    bit."""
    return {
        "ball_pos_b": T(mdp.ball_pos_b, {"ball_cfg": ball, **_robot(robot)}, history=history),
        "ball_lin_vel_b": T(mdp.ball_lin_vel_b, {"ball_cfg": ball, **_robot(robot)},
                            history=history),
    }


def ball_state_priv_terms(ball: SceneEntityCfg) -> dict:
    """Critic ball atom: the actor atom plus spin -> 9 dims, no history."""
    return {
        **ball_state_terms(ball),
        "ball_ang_vel_b": T(mdp.ball_ang_vel_b, {"ball_cfg": ball}),
    }


def privileged_robot_terms(base_lin_vel_sensor: str, feet_contact_sensor: str,
                           foot_height_sensor: str) -> dict:
    """Critic-only robot state, no history."""
    return {
        "base_lin_vel": T(envs_mdp.builtin_sensor, {"sensor_name": base_lin_vel_sensor}),
        "foot_height": T(vel_mdp.foot_height, {"sensor_name": foot_height_sensor}),
        "foot_air_time": T(vel_mdp.foot_air_time, {"sensor_name": feet_contact_sensor}),
        "foot_contact": T(vel_mdp.foot_contact, {"sensor_name": feet_contact_sensor}),
        "foot_contact_forces": T(vel_mdp.foot_contact_forces,
                                 {"sensor_name": feet_contact_sensor}),
    }


# ---------------------------------------------------------------------------
# Groups and the layout
# ---------------------------------------------------------------------------

def actor_group(*, command_name: str, ball: SceneEntityCfg, torso_ang_vel_sensor: str,
                torso_upvector_sensor: str, robot: str = "robot",
                action_name: str | None = None, corrupt: bool = True) -> ObservationGroupCfg:
    """The skill actor layout (103 dims x 3 history). ``robot`` / ``action_name``
    build it for another entity: the 1v1 frozen-skill inputs."""
    return grp({
        **proprio_terms(torso_ang_vel_sensor, torso_upvector_sensor, noisy=True,
                        robot=robot, action_name=action_name),
        **command_terms(command_name, robot=robot),
        **ball_state_terms(ball, history=HISTORY, robot=robot),
    }, corrupt=corrupt)


def critic_group(*, command_name: str, ball: SceneEntityCfg, torso_ang_vel_sensor: str,
                 torso_upvector_sensor: str, base_lin_vel_sensor: str,
                 feet_contact_sensor: str, foot_height_sensor: str) -> ObservationGroupCfg:
    return grp({
        **proprio_terms(torso_ang_vel_sensor, torso_upvector_sensor, noisy=False),
        **command_terms(command_name),
        **privileged_robot_terms(base_lin_vel_sensor, feet_contact_sensor, foot_height_sensor),
        **ball_state_priv_terms(ball),
    })


def joga_obs(**kw) -> dict[str, ObservationGroupCfg]:
    """The Joga observation layout: ``{"actor", "critic"}``. Keyword args are
    the sensor / command / ball names both groups need."""
    actor_kw = {k: kw[k] for k in ("command_name", "ball", "torso_ang_vel_sensor",
                                    "torso_upvector_sensor")}
    return {"actor": actor_group(**actor_kw), "critic": critic_group(**kw)}
