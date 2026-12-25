"""joga-clip-check — M1e: torque-speed clipping inside the training sim.

Builds ``Joga-Dribble`` (mujoco-warp, GPU) and steps uniform-random actions in
[-A, A] for each amplitude A. Every physics substep is wrapped: qd is
recorded at the substep's start (the state MuJoCo computes the servo force
from), and after the step MuJoCo's ``actuator_force`` is compared with the
envelope at that state. Reported per amplitude:

  excess  max over envs, joints, substeps of how far actuator_force lies
          outside [tau_lo, tau_hi] (N*m; 0 = always inside)
  active  share of (env, joint, substep) samples where the clip changed the
          target, so a pass is not vacuous

Pass: excess <= ``TOL`` at every amplitude. ``--no-clip`` is the negative
control: the same run with clipping off must show a large excess.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import tyro

from joga.core.actions import torque_envelope

__all__ = ["main"]

TOL = 1e-3
"""N*m. mujoco-warp is float32: ~1e-7 relative on torques up to 139 N*m,
plus the clip's own float32 arithmetic."""


@dataclass
class Cfg:
    num_envs: int = 64
    steps: int = 500
    amplitudes: tuple[float, ...] = (1.0, 5.0)
    device: str = "cuda:0"
    seed: int = 0
    clip: bool = True
    """False = negative control (clipping disabled; expected to FAIL)."""


def run(cfg: Cfg, amplitude: float) -> tuple[float, float, int]:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    env_cfg = load_env_cfg("Joga-Dribble")
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    env_cfg.actions["joint_pos"].clip_enabled = cfg.clip
    env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
    term = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    tid, ctrl = term._target_ids, term._ctrl_ids
    terms = term.clip_terms()

    stats = {"excess": torch.tensor(-float("inf"), device=cfg.device),
             "active": 0, "samples": 0}
    sim_step = env.sim.step

    def wrapped_step() -> None:
        qd = robot.data.joint_vel[:, tid].clone()
        wanted = term._processed_actions - robot.data.encoder_bias[:, tid]
        sent = robot.data.joint_pos_target[:, tid]
        stats["active"] += int(((sent - wanted).abs() > 1e-6).sum())
        stats["samples"] += sent.numel()
        sim_step()
        force = env.sim.data.actuator_force[:, ctrl]
        lo, hi = torque_envelope(qd, terms["tau_bar"], terms["qd_bar"])
        excess = torch.maximum(force - hi, lo - force).max()
        stats["excess"] = torch.maximum(stats["excess"], excess)

    env.sim.step = wrapped_step
    try:
        env.reset()
        g = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
        shape = (env.num_envs, env.single_action_space.shape[0])
        for _ in range(cfg.steps):
            a = amplitude * (2 * torch.rand(shape, generator=g, device=cfg.device) - 1)
            env.step(a)
    finally:
        env.close()
    return float(stats["excess"]), stats["active"] / stats["samples"], stats["samples"]


def main() -> None:
    cfg = tyro.cli(Cfg)
    failed = 0
    for amp in cfg.amplitudes:
        excess, active, n = run(cfg, amp)
        ok = excess <= TOL
        failed += not ok
        print(f"clip={cfg.clip} amplitude {amp:4.1f}: excess {excess:+.2e} N*m (tol {TOL:g})  "
              f"clip active {100 * active:.2f}% of {n} samples  {'PASS' if ok else 'FAIL'}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
