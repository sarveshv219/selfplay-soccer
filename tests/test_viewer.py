"""The recorded shot must be the browser's shot."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from joga.core.viewer import orbit_camera


@pytest.mark.parametrize("position", [(4.0, -1.3, 2.1), (-2.0, 3.0, 0.2), (0.5, 0.1, 6.0)])
def test_orbit_camera_matches_browser_eye_and_direction(position):
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="sphere" size=".1"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    scene = mujoco.MjvScene(model, maxgeom=10)
    look_at = np.array([0.4, -0.7, 1.0])
    mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, orbit_camera(np.array(position), look_at),
        mujoco.mjtCatBit.mjCAT_ALL, scene)
    eye = (scene.camera[0].pos + scene.camera[1].pos) / 2
    direction = look_at - position
    np.testing.assert_allclose(eye, position, atol=1e-5)
    np.testing.assert_allclose(
        scene.camera[0].forward, direction / np.linalg.norm(direction), atol=1e-5)
