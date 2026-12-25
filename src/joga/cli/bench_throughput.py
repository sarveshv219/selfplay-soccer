"""joga-bench — M1g: env throughput and GPU memory vs number of envs.

For each ``--num-envs`` value, a fresh subprocess builds ``--task`` and steps
it with zero actions: ``--warmup`` untimed steps (kernel compile, graph
capture), then ``--steps`` timed steps between two CUDA synchronizes.

Reported per N:
  env-steps/s   N * steps / wall time of the timed steps (one env-step = one
                50 Hz control step = 4 physics substeps)
  mem MiB       device-wide used memory (total - free from cudaMemGetInfo)
                before building the env, and its max sampled after build and
                after every timed step. Device-wide because mujoco-warp
                allocates outside torch's allocator; includes the CUDA
                context and any other process on the GPU.

Information for scaling later (PLAN.md D2), not a gate. Zero actions keep the
robot standing; a falling or kicking robot makes more contacts, so this is
not the cost of a training rollout.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass

import tyro

__all__ = ["main"]


@dataclass
class Cfg:
    task: str = "Joga-Dribble"
    num_envs: tuple[int, ...] = (2048, 4096, 8192, 16384)
    steps: int = 200
    warmup: int = 20
    device: str = "cuda:0"
    worker: bool = False
    """Internal: run one N in this process and print a JSON line."""


def _used_mib() -> float:
    import torch

    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def _worker(cfg: Cfg) -> dict:
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    n = cfg.num_envs[0]
    torch.cuda.init()
    base = _used_mib()
    env_cfg = load_env_cfg(cfg.task)
    env_cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
    peak = _used_mib()
    action = torch.zeros((n, env.single_action_space.shape[0]), device=cfg.device)
    env.reset()
    for _ in range(cfg.warmup):
        env.step(action)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(cfg.steps):
        env.step(action)
        peak = max(peak, _used_mib())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    env.close()
    return {"num_envs": n, "steps_per_s": n * cfg.steps / dt, "base_mib": base,
            "peak_mib": peak}


def main() -> None:
    cfg = tyro.cli(Cfg)
    if cfg.worker:
        print("JOGA_BENCH " + json.dumps(_worker(cfg)), flush=True)
        return
    print(f"{cfg.task}, zero actions, {cfg.warmup} warmup + {cfg.steps} timed steps")
    print(f"{'num_envs':>9} {'env-steps/s':>12} {'base MiB':>9} {'peak MiB':>9}")
    for n in cfg.num_envs:
        res = subprocess.run(
            [sys.executable, "-m", "joga.cli.bench_throughput", "--worker",
             "--task", cfg.task, "--num-envs", str(n), "--steps", str(cfg.steps),
             "--warmup", str(cfg.warmup), "--device", cfg.device],
            capture_output=True, text=True,
        )
        line = next((ln for ln in res.stdout.splitlines() if ln.startswith("JOGA_BENCH ")), None)
        if line is None:
            err = (res.stderr.strip().splitlines() or ["no output"])[-1]
            print(f"{n:>9} FAILED: {err[:150]}")
            continue
        r = json.loads(line.removeprefix("JOGA_BENCH "))
        print(f"{n:>9} {r['steps_per_s']:>12,.0f} {r['base_mib']:>9.0f} {r['peak_mib']:>9.0f}")


if __name__ == "__main__":
    main()
