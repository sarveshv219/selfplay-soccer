"""Domain randomization shared by every Joga skill (Tables III and V).

Applied unconditionally in training; ``strip_domain`` removes it for play and
eval builds (orcs ``_play_overrides`` rule: play subtracts DR).

Table III (robot, pushes) is already mjlab's G1 velocity set, value for value:
torso CoM offset (startup), encoder bias +-0.015 rad (startup), pushes every
[1, 3] s. Those events are kept from the base cfg; this module adds Table V
contact DR and moves foot-ground friction from startup to per episode.

Every randomizer is decorated with ``requires_model_fields`` so mujoco-warp
allocates per-world copies of the field; without it all worlds would share
one value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.dr._core import _randomize_model_field
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

__all__ = [
    "BALL_GROUND", "FOOT_BALL_DAMPRATIO", "FOOT_GROUND", "contact_domain_events",
    "geom_solimp", "geom_solref", "scene_pair_dampratio", "strip_domain",
]

# Table V, as given in the joga prompt. Keys are field axes.
BALL_GROUND = {
    "friction": {0: (0.5, 0.9), 1: (0.01, 0.6), 2: (0.014, 0.028)},  # A10: torsion as written (confirmed)
    "solref": {0: (0.05, 0.06), 1: (0.14, 0.20)},
    "solimp": {0: (0.8, 0.9), 1: (0.9, 0.98)},
}
FOOT_GROUND = {
    "friction": (0.3, 1.2),
    "solref": {0: (0.02, 0.03), 1: (0.9, 1.1)},
}
FOOT_BALL_DAMPRATIO = (0.135, 0.145)

_ROBOT = SceneEntityCfg("robot")


@requires_model_fields("geom_solref")
def geom_solref(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, ranges,
                asset_cfg: SceneEntityCfg = _ROBOT, shared_random: bool = False) -> None:
    """Absolute geom solref (axis 0 timeconst, axis 1 dampratio)."""
    _randomize_model_field(env, env_ids, "geom_solref", entity_type="geom", ranges=ranges,
                           asset_cfg=asset_cfg, shared_random=shared_random,
                           default_axes=[0, 1], valid_axes=[0, 1])


@requires_model_fields("geom_solimp")
def geom_solimp(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, ranges,
                asset_cfg: SceneEntityCfg = _ROBOT, shared_random: bool = False) -> None:
    """Absolute geom solimp (axis 0 dmin, 1 dmax, 2 width, 3 midpoint, 4 power)."""
    _randomize_model_field(env, env_ids, "geom_solimp", entity_type="geom", ranges=ranges,
                           asset_cfg=asset_cfg, shared_random=shared_random,
                           default_axes=[0, 1], valid_axes=[0, 1, 2, 3, 4])


@requires_model_fields("pair_solref")
def scene_pair_dampratio(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                         pair_names: tuple[str, ...], dampratio_range: tuple[float, float]) -> None:
    """Absolute dampratio (solref axis 1) of scene-level ``<pair>``s, by name.

    mjlab's ``dr.pair_friction`` selects pairs through an entity; the foot-ball
    pairs join two entities and live on the scene, so they are addressed by
    their global MuJoCo pair id instead.
    """
    m = env.sim.mj_model
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_PAIR, n) for n in pair_names]
    if min(ids) < 0:
        raise ValueError(f"unknown pair in {pair_names}")
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    pid = torch.tensor(ids, device=env.device)
    values = torch.empty(len(env_ids), len(ids), device=env.device).uniform_(*dampratio_range)
    env.sim.model.pair_solref[env_ids[:, None], pid[None, :], 1] = values


def contact_domain_events(*, sole_geoms: tuple[str, ...], ball_name: str, ball_geom: str,
                          foot_ball_pairs: tuple[str, ...]) -> dict[str, EventTermCfg]:
    """Table V contact DR, every term per reset (= per episode)."""
    soles = SceneEntityCfg("robot", geom_names=sole_geoms)
    ball = SceneEntityCfg(ball_name, geom_names=(ball_geom,))
    return {
        # Foot-ground: the sole capsules carry priority 1 over the terrain, so
        # their params are the contact's. One value shared by all 14 capsules.
        "foot_friction": EventTermCfg(
            mode="reset", func=dr.geom_friction,
            params={"asset_cfg": soles, "operation": "abs", "ranges": FOOT_GROUND["friction"],
                    "shared_random": True}),
        "foot_solref": EventTermCfg(
            mode="reset", func=geom_solref,
            params={"asset_cfg": soles, "ranges": FOOT_GROUND["solref"], "shared_random": True}),
        # Ball-ground: the ball has the highest priority, so its geom params are
        # the contact's (and also the ball's with the robot's other links).
        "ball_friction": EventTermCfg(
            mode="reset", func=dr.geom_friction,
            params={"asset_cfg": ball, "operation": "abs", "axes": [0, 1, 2],
                    "ranges": BALL_GROUND["friction"]}),
        "ball_solref": EventTermCfg(
            mode="reset", func=geom_solref,
            params={"asset_cfg": ball, "ranges": BALL_GROUND["solref"]}),
        "ball_solimp": EventTermCfg(
            mode="reset", func=geom_solimp,
            params={"asset_cfg": ball, "ranges": BALL_GROUND["solimp"]}),
        # Foot-ball: the explicit pairs.
        "foot_ball_dampratio": EventTermCfg(
            mode="reset", func=scene_pair_dampratio,
            params={"pair_names": foot_ball_pairs, "dampratio_range": FOOT_BALL_DAMPRATIO}),
    }


_DOMAIN_EVENTS = ("push_robot", "foot_friction", "foot_solref", "ball_friction",
                  "ball_solref", "ball_solimp", "foot_ball_dampratio", "base_com",
                  "encoder_bias")


def strip_domain(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Remove every DR event (nominal physics, no pushes) and obs corruption."""
    for name in _DOMAIN_EVENTS:
        cfg.events.pop(name, None)
    for group in cfg.observations.values():
        group.enable_corruption = False
    return cfg
