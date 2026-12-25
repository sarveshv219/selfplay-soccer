"""Viser play viewer with a Record button.

Every control step the selected env is rendered with MuJoCo's offscreen renderer,
from one of two cameras:

- "Fixed": the env cfg's ``viewer`` camera. Offered, and the default, when that
  cfg has ``origin_type = WORLD``; the browser then opens on the same view.
- "Browser view": the live camera of the browser that pressed Record.

One frame per control step, so the mp4 plays at real time
(``fps = 1 / step_dt``) however slowly the viewer runs. The approach (viser as
the viewfinder, MuJoCo as the film) follows ``vibe.viz.recorder``.

The buttons only queue viewer actions; the renderer and the video writer are
created, used and closed on the viewer's loop thread, because a GL context
belongs to the thread that made it.
"""

from __future__ import annotations

import copy
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mediapy
import mujoco
import numpy as np
import viser
from mjlab.viewer import ViserPlayViewer
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viser import viewer as viser_viewer
from mjlab.viewer.viser.scene import MjlabViserScene

__all__ = ["RecordingViserPlayViewer", "orbit_camera"]

RESOLUTIONS = {"1280x720": (1280, 720), "1920x1080": (1920, 1080)}
FIXED, BROWSER = "Fixed", "Browser view"
CONNECT_DELAY_S = 0.5
"""mjviser places a new browser's camera in its own connect callback, on another
thread; ours waits this long so that it runs last."""


class _WorldScene(MjlabViserScene):
    """Opens with "Track camera" off, so the world stays still in the browser."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.camera_tracking_enabled = False


def orbit_camera(position: np.ndarray, look_at: np.ndarray) -> mujoco.MjvCamera:
    """MuJoCo free camera at ``position`` looking at ``look_at`` (world, z up)."""
    forward = np.asarray(look_at, dtype=float) - np.asarray(position, dtype=float)
    distance = max(float(np.linalg.norm(forward)), 1e-6)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE.value
    cam.fixedcamid = cam.trackbodyid = -1
    cam.lookat[:] = look_at
    cam.distance = distance
    cam.azimuth = np.rad2deg(np.arctan2(forward[1], forward[0]))
    cam.elevation = np.rad2deg(np.arcsin(np.clip(forward[2] / distance, -1.0, 1.0)))
    return cam


class RecordingViserPlayViewer(ViserPlayViewer):
    """``ViserPlayViewer`` plus a Record folder. Clips go to ``video_dir``."""

    def __init__(self, *args, video_dir: Path, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._video_dir = Path(video_dir)
        self._client: viser.ClientHandle | None = None
        self._renderer: OffscreenRenderer | None = None
        self._writer: mediapy.VideoWriter | None = None
        self._frames = 0

    # GUI.

    def setup(self) -> None:
        fixed = self.cfg.origin_type == self.cfg.OriginType.WORLD
        if fixed:
            with patch.object(viser_viewer, "MjlabViserScene", _WorldScene):
                super().setup()
            self._server.on_client_connect(self._open_on_fixed_view)
        else:
            super().setup()
        gui = self._server.gui
        with gui.add_folder("Record", order=-1):  # above the tabs
            self._res = gui.add_dropdown("Resolution", options=tuple(RESOLUTIONS))
            self._camera = gui.add_dropdown(
                "Camera", options=(FIXED, BROWSER) if fixed else (BROWSER,))
            self._rec_button = gui.add_button(
                "Record", color="red", icon=viser.Icon.PLAYER_RECORD)
            self._stop_button = gui.add_button(
                "Stop", icon=viser.Icon.PLAYER_STOP, visible=False)
            self._rec_status = gui.add_markdown("")
        self._rec_button.on_click(
            lambda e: self.request_action("CUSTOM", {"type": "record", "client": e.client}))
        self._stop_button.on_click(
            lambda _: self.request_action("CUSTOM", {"type": "record_stop"}))

    def _open_on_fixed_view(self, client: viser.ClientHandle) -> None:
        time.sleep(CONNECT_DELAY_S)
        az, el = np.deg2rad(self.cfg.azimuth), np.deg2rad(self.cfg.elevation)
        forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        look_at = np.array(self.cfg.lookat, dtype=float)
        client.camera.position = look_at - self.cfg.distance * forward
        client.camera.look_at = look_at

    def _handle_custom_action(self, action, payload: Any | None) -> bool:
        kind = payload.get("type") if isinstance(payload, dict) else None
        if kind == "record":
            self._guard(self._start, payload["client"])
            return True
        if kind == "record_stop":
            self._guard(self._stop)
            return True
        return super()._handle_custom_action(action, payload)

    # Recording (loop thread only).

    def _execute_step(self) -> bool:
        ok = super()._execute_step()
        if ok and self._writer is not None:
            self._guard(self._capture)
        return ok

    def close(self) -> None:
        self._guard(self._stop)
        super().close()

    def _guard(self, fn, *args) -> None:
        """A failed recording must not end the play session."""
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._release()
            self._rec_status.content = f"**Recording failed:** {type(exc).__name__}: {exc}"

    def _start(self, client: viser.ClientHandle | None) -> None:
        if self._writer is not None:
            return
        self._client = client if self._camera.value == BROWSER else None
        if self._client is None and self._camera.value == BROWSER:
            raise RuntimeError("no browser attached to the Record click")
        width, height = RESOLUTIONS[self._res.value]
        env = self.env.unwrapped
        cfg = copy.copy(env.cfg.viewer)
        cfg.width, cfg.height = width, height
        cfg.env_idx, cfg.max_extra_envs = self._scene.env_idx, 0
        cfg.origin_type = cfg.OriginType.WORLD
        if self._client is not None:
            # Field of view and shadow/clip range are fixed when the clip starts.
            camera = self._client.camera
            cfg.fovy = float(np.rad2deg(camera.fov))
            cfg.distance = float(np.linalg.norm(np.subtract(camera.position, camera.look_at)))
        self._renderer = OffscreenRenderer(
            # A real copy: the renderer's own is shallow and it edits the model.
            model=copy.deepcopy(env.sim.mj_model), cfg=cfg, scene=env.scene,
            sim_model=env.sim.model, expanded_fields=env.sim.expanded_fields)
        self._renderer.initialize()

        source = Path(self._ckpt_mgr.current_name).stem if self._ckpt_mgr else "play"
        self._video_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._video_dir / f"{source}_{datetime.now():%Y-%m-%d_%H-%M-%S}.mp4"
        self._writer = mediapy.VideoWriter(
            self._path, shape=(height, width), fps=1.0 / env.step_dt)
        self._writer.__enter__()
        self._frames = 0
        self._rec_button.visible, self._stop_button.visible = False, True
        self._rec_status.content = "**Recording**" + (
            " (paused: press Play to roll)" if self._is_paused else "")

    def _capture(self) -> None:
        env = self.env.unwrapped
        camera = None  # the renderer's own: the cfg's fixed camera
        if self._client is not None:
            # With "Track camera" on, viser shows the world shifted by minus the
            # tracked body's position; undo it with this step's state.
            origin = np.zeros(3)
            body = self._scene._tracked_body_id
            if self._scene.camera_tracking_enabled and body is not None:
                origin = env.sim.data.xpos[self._renderer._cfg.env_idx, body].cpu().numpy()
            view = self._client.camera
            camera = orbit_camera(view.position + origin, view.look_at + origin)
        debug = env.update_visualizers if self._scene.debug_visualization_enabled else None
        self._renderer.update(env.sim.data, debug_vis_callback=debug, camera=camera)
        self._writer.add_image(self._renderer.render())
        self._frames += 1
        if self._frames % 25 == 0:
            self._rec_status.content = f"**Recording** {self._frames * env.step_dt:.1f} s"

    def _stop(self) -> None:
        if self._writer is None:
            return
        self._release()
        seconds = self._frames * self.env.unwrapped.step_dt
        if self._frames == 0:
            self._path.unlink(missing_ok=True)
            self._rec_status.content = "Nothing recorded (no steps ran)"
            return
        self._rec_status.content = f"Saved {seconds:.1f} s to `{self._path}`"
        print(f"[INFO]: Saved {seconds:.1f} s to {self._path}")

    def _release(self) -> None:
        writer, renderer = self._writer, self._renderer
        self._writer = self._renderer = self._client = None
        self._rec_button.visible, self._stop_button.visible = True, False
        if renderer is not None:
            renderer.close()
        if writer is not None:
            writer.close()
