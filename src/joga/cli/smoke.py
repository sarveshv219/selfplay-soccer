"""joga-smoke — build every registered Joga env and step it with random actions.

M0 check (PLAN.md §1): each ``Joga-*`` task builds at ``--num-envs`` and runs
``--steps`` uniform-random actions in [-1, 1] with every observation finite.
Prints one line per task and exits non-zero if any task fails.

    uv run joga-smoke                 # all Joga-* tasks, 16 envs, 100 steps
    uv run joga-smoke --task Joga-Dribble --play
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import tyro

__all__ = ["main", "smoke"]


@dataclass
class SmokeCfg:
    task: str | None = None
    """One task id; default every registered ``Joga-*`` id."""
    num_envs: int = 16
    steps: int = 100
    play: bool = False
    """Build the play cfg instead of the training cfg."""
    device: str | None = None
    """Default ``cuda:0`` when available, else ``cpu``."""


def _obs_finite(obs: dict) -> bool:
    return all(torch.isfinite(v).all().item() for v in obs.values())


def smoke(task_id: str, cfg: SmokeCfg, device: str) -> str | None:
    """Return None on success, else a one-line failure reason."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    env_cfg = load_env_cfg(task_id, play=cfg.play)
    env_cfg.scene.num_envs = cfg.num_envs
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    try:
        obs, _ = env.reset()
        if not _obs_finite(obs):
            return "non-finite obs after reset"
        action_dim = env.single_action_space.shape[0]
        for step in range(cfg.steps):
            action = 2 * torch.rand((env.num_envs, action_dim), device=device) - 1
            obs, reward, *_ = env.step(action)
            if not _obs_finite(obs) or not torch.isfinite(reward).all():
                return f"non-finite obs/reward at step {step}"
    finally:
        env.close()
    return None


def main() -> None:
    cfg = tyro.cli(SmokeCfg)
    import mjlab  # noqa: F401 — runs task discovery
    from mjlab.tasks.registry import list_tasks

    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    tasks = [cfg.task] if cfg.task else [t for t in list_tasks() if t.startswith("Joga-")]
    if not tasks:
        raise SystemExit("no Joga-* tasks registered")
    failed = 0
    for task_id in tasks:
        reason = smoke(task_id, cfg, device)
        status = "ok" if reason is None else f"FAIL: {reason}"
        print(f"{task_id}: {status} ({cfg.num_envs} envs x {cfg.steps} steps, "
              f"play={cfg.play}, {device})")
        failed += reason is not None
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
