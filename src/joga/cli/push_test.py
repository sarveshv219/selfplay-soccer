"""joga-push-test — does a robot sweeping into the ball push it ahead?

Physics check, no policy. In the real Joga-Dribble env (robot, ball, terrain
and foot-ball pairs as in training) each robot holds its default pose (zero
action) while its root is driven along its own heading at a fixed speed: the
root pose and velocity are rewritten before every control step, so the
feet sweep forward at standing height. The ball starts
``--ball-ahead`` m ahead of the pelvis, at rest, with a lateral offset.

Envs are split evenly over the ``--speeds`` x ``--offsets-cm`` grid. Per env:
  touched      the ball's horizontal speed ever exceeded ``TOUCH_SPEED``
  along/v      mean ball velocity along the heading from the first touch to
               the end, divided by the sweep speed v
  lat/v        same for the absolute lateral velocity
  peak/v       highest ball velocity along the heading within
               ``IMPACT_WINDOW_S`` of the first touch, divided by v. A rigid
               body at v hitting a free ball head-on launches it at
               (1 + e) v, e = restitution, so 1-2 is physical
  ahead        at the end the ball is ahead of the pelvis (heading-frame
               x > 0), i.e. it was not run over or passed through
  z_max        highest ball-centre height above its start (m)

Pass (decided before the first run, notes/M2.md): for offsets of 0 and
5 cm, at least ``PASS_FRACTION`` of the envs at every speed are touched,
end ahead, and have along/v >= ``MIN_ALONG_RATIO``. Larger offsets are
reported only (the ball may glance off a foot).

*First run, 2026-11-01: FAIL, but the gate does not measure what it was meant
to.* A ball dead ahead meets the inner toe corners of both feet (ankles
0.238 m apart), wedges, and the rigid stance passes over it; a deflected ball
is also left behind because the sweep cannot steer. ``ahead`` and ``along/v``
therefore mix contact physics with sweep geometry; ``peak/v`` isolates the
impact: median 0.9-2.0 in every cell, nominal and DR (notes/M2.md).

Episode terminations and pushes are removed; ``--play`` selects nominal
physics (DR off), otherwise the training cfg's DR is sampled. ``--viewer``
shows the same sweep in viser, restarting every ``--duration-s``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import tyro

__all__ = ["main"]

TOUCH_SPEED = 0.05
IMPACT_WINDOW_S = 0.3
PASS_FRACTION = 0.9
MIN_ALONG_RATIO = 0.8
GATED_OFFSETS_CM = (0.0, 5.0)


@dataclass
class Cfg:
    task: str = "Joga-Dribble"
    speeds: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5)
    offsets_cm: tuple[float, ...] = (0.0, 5.0, 10.0)
    envs_per_cell: int = 64
    ball_ahead: float = 0.4
    duration_s: float = 4.0
    play: bool = True
    seed: int = 0
    device: str = "cuda:0"
    viewer: bool = False
    """Watch the sweep in viser instead of measuring; it restarts every
    ``duration_s``. Use a small ``--envs-per-cell`` (e.g. 1)."""


def _make_env(cfg: Cfg):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    n = len(cfg.speeds) * len(cfg.offsets_cm) * cfg.envs_per_cell
    env_cfg = load_env_cfg(cfg.task, play=cfg.play)
    env_cfg.scene.num_envs = n
    env_cfg.seed = cfg.seed
    env_cfg.episode_length_s = 1e9
    env_cfg.terminations = {}
    env_cfg.events.pop("push_robot", None)
    return ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)


class Sweep:
    """Scripted "policy": rewrites the robot root on each call, returns zero
    action. ``reset()`` (after an env reset) places the ball and restarts."""

    def __init__(self, env, cfg: Cfg, loop: bool = False):
        cells = [(v, o) for v in cfg.speeds for o in cfg.offsets_cm]
        dev = env.device
        self.env, self.cfg, self.loop, self.cells = env, cfg, loop, cells
        self.robot, self.ball = env.scene["robot"], env.scene["ball"]
        self.v = torch.tensor([c[0] for c in cells], device=dev).repeat_interleave(
            cfg.envs_per_cell)
        self.offset = torch.tensor([c[1] / 100 for c in cells], device=dev).repeat_interleave(
            cfg.envs_per_cell)
        self.steps = round(cfg.duration_s / env.step_dt)
        self.action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=dev)
        self.reset()

    def reset(self) -> None:
        from mjlab.utils.lab_api.math import quat_apply, yaw_quat

        n, dev = self.env.num_envs, self.env.device
        self.p0 = self.robot.data.root_link_pos_w.clone()
        q0 = self.robot.data.root_link_quat_w.clone()
        qy = yaw_quat(q0)
        self.fwd = quat_apply(qy, torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3))
        self.left = quat_apply(qy, torch.tensor([0.0, 1.0, 0.0], device=dev).expand(n, 3))
        b = self.ball.data.root_link_pos_w.clone()
        b[:, :2] = (self.p0 + self.cfg.ball_ahead * self.fwd
                    + self.offset.unsqueeze(1) * self.left)[:, :2]
        ball_state = torch.zeros(n, 13, device=dev)
        ball_state[:, :3] = b
        ball_state[:, 3] = 1.0
        self.ball.write_root_state_to_sim(ball_state)
        self.z0 = b[:, 2].clone()
        self.root = torch.zeros(n, 13, device=dev)
        self.root[:, 3:7] = q0
        self.root[:, 7:10] = self.v.unsqueeze(1) * self.fwd
        self.k = 0

    def __call__(self, obs=None) -> torch.Tensor:
        del obs
        if self.loop and self.k >= self.steps:
            self.env.reset()
            self.reset()
        self.root[:, :3] = self.p0 + (self.k * self.env.step_dt) * self.v.unsqueeze(1) * self.fwd
        self.robot.write_root_state_to_sim(self.root)
        self.k += 1
        return self.action


def view(cfg: Cfg) -> None:
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.viewer import ViserPlayViewer

    env = _make_env(cfg)
    env.reset()
    sweep = Sweep(env, cfg, loop=True)
    ViserPlayViewer(RslRlVecEnvWrapper(env), sweep).run()


def run(cfg: Cfg) -> dict[tuple[float, float], dict[str, float]]:
    env = _make_env(cfg)
    env.reset()
    sweep = Sweep(env, cfg)
    n, dev = env.num_envs, env.device
    ball, fwd, left, cell_v = sweep.ball, sweep.fwd, sweep.left, sweep.v
    t_touch = torch.full((n,), -1, device=dev, dtype=torch.long)
    along_sum = torch.zeros(n, device=dev)
    lat_sum = torch.zeros(n, device=dev)
    count = torch.zeros(n, device=dev)
    z_max = torch.zeros(n, device=dev)
    peak = torch.zeros(n, device=dev)
    window = round(IMPACT_WINDOW_S / env.step_dt)
    with torch.inference_mode():
        for k in range(sweep.steps):
            env.step(sweep())
            vb = ball.data.root_link_lin_vel_w
            touched_now = torch.norm(vb[:, :2], dim=1) > TOUCH_SPEED
            t_touch = torch.where((t_touch < 0) & touched_now, k, t_touch)
            live = (t_touch >= 0).float()
            along_now = torch.sum(vb * fwd, dim=1)
            along_sum += live * along_now
            in_window = (t_touch >= 0) & (k - t_touch <= window)
            peak = torch.where(in_window, torch.maximum(peak, along_now), peak)
            lat_sum += live * torch.sum(vb * left, dim=1).abs()
            count += live
            z_max = torch.maximum(z_max, ball.data.root_link_pos_w[:, 2] - sweep.z0)
        rel = ball.data.root_link_pos_w - sweep.robot.data.root_link_pos_w
        ahead = torch.sum(rel * fwd, dim=1) > 0
    env.close()
    cells = sweep.cells

    touched = t_touch >= 0
    along = along_sum / count.clamp(min=1) / cell_v
    lat = lat_sum / count.clamp(min=1) / cell_v
    ok = touched & ahead & (along >= MIN_ALONG_RATIO)
    out = {}
    for i, c in enumerate(cells):
        s = slice(i * cfg.envs_per_cell, (i + 1) * cfg.envs_per_cell)
        t = touched[s]
        out[c] = {
            "touched": t.float().mean().item(),
            "t_touch_s": (t_touch[s][t].float().mean() * env.step_dt).item() if t.any() else float("nan"),
            "along/v": along[s][t].mean().item() if t.any() else float("nan"),
            "lat/v": lat[s][t].mean().item() if t.any() else float("nan"),
            "peak/v": (peak[s][t] / cell_v[s][t]).median().item() if t.any() else float("nan"),
            "ahead": ahead[s].float().mean().item(),
            "z_max": z_max[s].max().item(),
            "ok": ok[s].float().mean().item(),
        }
    return out


def main() -> None:
    cfg = tyro.cli(Cfg)
    if cfg.viewer:
        view(cfg)
        return
    res = run(cfg)
    mode = "play cfg (nominal)" if cfg.play else "train cfg (DR on)"
    print(f"{cfg.task} push test, {mode}, {cfg.envs_per_cell} envs/cell, ball "
          f"{cfg.ball_ahead} m ahead, {cfg.duration_s} s")
    keys = list(next(iter(res.values())))
    print(f"{'v m/s':>6} {'off cm':>6} " + " ".join(f"{k:>9}" for k in keys))
    passed = True
    for (v, o), r in res.items():
        print(f"{v:6.2f} {o:6.1f} " + " ".join(f"{r[k]:9.3f}" for k in keys))
        if o in GATED_OFFSETS_CM and r["ok"] < PASS_FRACTION:
            passed = False
    print("PASS" if passed else "FAIL")


if __name__ == "__main__":
    main()
