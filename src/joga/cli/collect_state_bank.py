"""joga-collect-bank — roll out a frozen dribble policy and save its states.

The bank for distributional skill chaining (paper §III-C, PLAN.md M5): the
dribble ``--checkpoint`` runs deterministically (action = mean) on the
dribble task's training cfg (DR, pushes and its command distribution on;
loading the checkpoint restores its curriculum stage). After every
``--stride`` control steps, each env whose episode is at least
``--transient-s`` old contributes one entry; entries are kept until
``--size``. A fall or ball loss resets the env, which restarts its
transient, so reset states never enter the bank.

Entries are heading-frame states (``joga.tasks.strike.state_bank``), saved
to ``--out`` with a ``meta`` dict. The summary printed at the end gives
percentiles of ball speed, pelvis speed and ball offset in the heading frame.
"""

from __future__ import annotations

import datetime
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro

from joga.tasks.strike.state_bank import BANK_FIELDS, DEFAULT_BANK, to_heading_frame

__all__ = ["main"]


@dataclass
class Cfg:
    checkpoint: str
    task: str = "Joga-Dribble"
    out: Path = DEFAULT_BANK
    size: int = 1_000_000
    num_envs: int = 4096
    transient_s: float = 2.0
    """Episode start excluded from the bank (PLAN.md M5)."""
    stride: int = 10
    """Control steps between samples of the same env (0.2 s at 50 Hz)."""
    seed: int = 0
    device: str = "cuda:0"


def collect(cfg: Cfg) -> dict[str, torch.Tensor]:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    env_cfg = load_env_cfg(cfg.task)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    agent_cfg = load_rl_cfg(cfg.task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(cfg.task) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=cfg.device)
    runner.load(cfg.checkpoint, load_cfg={"actor": True}, strict=True, map_location=cfg.device)
    policy = runner.get_inference_policy(device=cfg.device)

    robot, ball = env.scene["robot"], env.scene["ball"]
    min_len = round(cfg.transient_s / env.step_dt)
    chunks: dict[str, list[torch.Tensor]] = {f: [] for f in BANK_FIELDS}
    n, k = 0, 0
    obs = wrapped.get_observations()
    with torch.inference_mode():
        while n < cfg.size:
            obs, _, _, _ = wrapped.step(policy(obs))
            k += 1
            if k % cfg.stride:
                continue
            keep = env.episode_length_buf >= min_len
            if not keep.any():
                continue
            entry = to_heading_frame(
                robot.data.root_link_pos_w[keep], robot.data.root_link_quat_w[keep],
                robot.data.root_link_lin_vel_w[keep], robot.data.root_link_ang_vel_w[keep],
                robot.data.joint_pos[keep], robot.data.joint_vel[keep],
                ball.data.root_link_pos_w[keep], ball.data.root_link_lin_vel_w[keep],
                ball.data.root_link_ang_vel_w[keep])
            for f in BANK_FIELDS:
                chunks[f].append(entry[f].cpu())
            n += int(keep.sum())
    env.close()
    return {f: torch.cat(chunks[f])[: cfg.size] for f in BANK_FIELDS}


def _summary(bank: dict[str, torch.Tensor]) -> None:
    q = torch.tensor([0.05, 0.5, 0.95])
    rows = {
        "ball speed xy (m/s)": torch.norm(bank["ball_lin_vel_h"][:, :2], dim=1),
        "pelvis speed xy (m/s)": torch.norm(bank["base_lin_vel_h"][:, :2], dim=1),
        "ball x ahead (m)": bank["ball_pos_h"][:, 0],
        "ball y left (m)": bank["ball_pos_h"][:, 1],
        "ball distance xy (m)": torch.norm(bank["ball_pos_h"][:, :2], dim=1),
        "pelvis z (m)": bank["base_z"][:, 0],
    }
    print(f"{len(bank['base_z'])} entries; percentiles 5 / 50 / 95:")
    for name, v in rows.items():
        p5, p50, p95 = torch.quantile(v, q).tolist()
        print(f"  {name:<22} {p5:7.3f} {p50:7.3f} {p95:7.3f}")


def main() -> None:
    cfg = tyro.cli(Cfg)
    bank = collect(cfg)
    meta = {**{k: str(v) for k, v in asdict(cfg).items()},
            "created": datetime.datetime.now().isoformat(timespec="seconds")}
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**bank, "meta": meta}, cfg.out)
    print(f"wrote {cfg.out}")
    _summary(bank)


if __name__ == "__main__":
    main()
