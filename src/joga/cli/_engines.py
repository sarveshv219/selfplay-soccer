"""Single-world ball scenes for the M1 physics checks, steppable on two engines.

``build_ball_scene`` assembles mjlab's ground plane + the FIFA ball through
mjlab's ``Scene`` (so names, priorities and the plane match training), lets
the caller edit the spec, compiles it and applies the ``Joga-Dribble``
training solver options (dt, integrator, solver, cone, iterations).

``make_engine("mujoco" | "warp", ...)`` returns the same stepping interface
on CPU MuJoCo (the reference) or mujoco-warp with one world (the training
engine). The warp engine copies state back into an ``MjData`` every step,
so the checks read both engines the same way.
"""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np

__all__ = ["ENGINES", "Engine", "build_ball_scene", "make_engine"]

ENGINES = ("mujoco", "warp")
BALL_GEOM = "ball/ball_collision"


def build_ball_scene(edit: Callable[[mujoco.MjSpec], None] | None = None) -> mujoco.MjModel:
    from mjlab.scene import Scene, SceneCfg
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.terrains import TerrainEntityCfg

    from joga.assets import ball_entity_cfg

    scene = Scene(SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"ball": ball_entity_cfg()},
        num_envs=1,
    ), device="cpu")
    if edit is not None:
        edit(scene.spec)
    model = scene.compile()
    load_env_cfg("Joga-Dribble").sim.mujoco.apply(model)
    return model


class Engine:
    def __init__(self, model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray,
                 xfrc_applied: np.ndarray | None = None):
        self.m = model
        self.d = mujoco.MjData(model)
        self.d.qpos[:] = qpos
        self.d.qvel[:] = qvel
        if xfrc_applied is not None:  # constant per-body wrench (nbody, 6)
            self.d.xfrc_applied[:] = xfrc_applied
        mujoco.mj_forward(model, self.d)
        self.ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
        ball_joint = model.body_jntadr[model.geom_bodyid[self.ball_geom]]
        self._qadr = model.jnt_qposadr[ball_joint]
        self._vadr = model.jnt_dofadr[ball_joint]

    def step(self) -> None:
        mujoco.mj_step(self.m, self.d)

    def ball_contacts(self) -> np.ndarray:
        """Geom ids touching the ball this step."""
        # `geom` (ncon, 2), not geom1/geom2: mujoco_warp.get_data_into fills
        # only `geom` (verified 2026-10-27, mujoco-warp 3.11.0).
        geoms = np.asarray(self.d.contact.geom)[: self.d.ncon]
        hit = geoms[(geoms == self.ball_geom).any(axis=1)]
        return hit[hit != self.ball_geom]

    def in_contact(self) -> bool:
        return self.ball_contacts().size > 0

    @property
    def pos(self) -> np.ndarray:
        return self.d.qpos[self._qadr:self._qadr + 3].copy()

    @property
    def vel(self) -> np.ndarray:
        # free joint: linear velocity is in the world frame
        return self.d.qvel[self._vadr:self._vadr + 3].copy()


class WarpEngine(Engine):
    def __init__(self, model, qpos, qvel, xfrc_applied=None):
        import mujoco_warp as mjw

        super().__init__(model, qpos, qvel, xfrc_applied)
        self._mjw = mjw
        self._wm = mjw.put_model(model)
        self._wd = mjw.put_data(model, self.d, nconmax=64, njmax=640)

    def step(self) -> None:
        self._mjw.step(self._wm, self._wd)
        self._mjw.get_data_into(self.d, self.m, self._wd)


def make_engine(name: str, model, qpos, qvel, xfrc_applied=None) -> Engine:
    return {"mujoco": Engine, "warp": WarpEngine}[name](model, qpos, qvel, xfrc_applied)
