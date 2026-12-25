"""joga-eval-strike — strike quality of a trained shoot/pass checkpoint (PLAN.md M4).

Design. One env build; then for every (start type, command-speed bin) cell:
the command's ``speed_range`` is set to the bin, the bank reset's
``fraction`` to 0 (standing start) or 1 (dribble-bank start), and all
``--num-envs`` envs are reset together. The deterministic actor (action =
mean) runs until every env has ended its FIRST episode; later episodes are
ignored, so short episodes (fast strikes, early falls) are not
over-represented. Curricula are removed so they cannot overwrite the bin.
Default is the play cfg (no DR, no pushes, no obs noise); ``--dr`` uses the
training cfg instead. Same ``--seed`` for every cell, re-applied before each.

Per episode (one per env):
  struck      the task's strike detector fired (StrikeCommand: foot-ball
              touch in this or the previous control step AND ball speed xy
              > 0.7 ||v_cmd||, ASSUMPTIONS A27)
  t_strike    control steps from reset to the strike, x step_dt (s)
  v_peak      ball velocity at the control step of max ball speed xy within
              I_win (the 10 control steps starting at the strike step, ball
              state read at the end of each step)
  end reason  the termination that ended the episode (fell_over,
              after_strike = 2 s after a strike, time_out = 6 s, ...)

Reported per cell (over the episodes in it):
  missed %        episodes that ended without a strike (any reason)
  fall_pre %      ended by fell_over before a strike
  fall_post %     ended by fell_over after a strike (within the 2 s tail)
  t_strike        median over struck episodes (s)
  spd_err         | ||v_peak,xy|| - ||v_cmd|| | (m/s): median and 90th pct, struck only
  spd_ratio       ||v_peak,xy|| / ||v_cmd||: median, struck only
  head_err        |angle(v_peak,xy) - angle(v_cmd)| (deg): median and 90th pct, struck only
  vz_peak         v_z at the peak step (m/s): median, struck only (loft, for pass)
  kernel          mean over struck episodes and their I_win steps of
                  exp(-||v_ball,xy - v_cmd||^2), i.e. ball_exit_velocity's
                  raw value with delta_z = 0 (1 = perfect; training-log comparable)

Limits: "struck" is our detector, not a human judgement of a kick; the peak is
sampled at 50 Hz, so a peak between control steps is missed; a strike in the
same control step as a termination is not seen (the env has already reset).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro

__all__ = ["main"]

STARTS = {"standing": 0.0, "bank": 1.0}


@dataclass
class Cfg:
    checkpoint: str
    task: str = "Joga-Shoot-Dsc"
    num_envs: int = 4096
    bins: tuple[float, ...] = (6.0, 8.0, 10.0, 12.0)
    """Command-speed bin edges (m/s); one cell per consecutive pair."""
    starts: tuple[str, ...] = ("standing", "bank")
    dr: bool = False
    """Training cfg (DR, pushes, obs noise) instead of the play cfg."""
    seed: int = 0
    out: Path | None = None
    """Optional JSON with every cell's numbers."""
    device: str = "cuda:0"


def _pct(x: torch.Tensor, q: float) -> float:
    return float(torch.quantile(x, q)) if len(x) else math.nan


@torch.inference_mode()
def run_cell(env, wrapped, policy, cmd_term, bank_term, start: str,
             speed: tuple[float, float], seed: int) -> dict[str, float]:
    n, dev = env.num_envs, env.device
    cmd_term.cfg.speed_range = speed
    if bank_term is not None:
        bank_term.params["fraction"] = STARTS[start]
    elif start != "standing":
        raise ValueError(f"task has no bank reset; cannot evaluate start '{start}'")
    torch.manual_seed(seed)
    obs, _ = wrapped.reset()
    ball = env.scene["ball"]
    tm = env.termination_manager

    cmd = cmd_term.vel_command_w[:, :2].clone()
    active = torch.ones(n, dtype=torch.bool, device=dev)   # first episode not ended yet
    struck = torch.zeros(n, dtype=torch.bool, device=dev)
    t_strike = torch.full((n,), math.nan, device=dev)
    peak = torch.zeros(n, device=dev)
    v_peak = torch.zeros(n, 3, device=dev)
    k_sum = torch.zeros(n, device=dev)
    k_cnt = torch.zeros(n, device=dev)
    reason = torch.full((n,), -1, dtype=torch.long, device=dev)
    names = list(tm.active_terms)
    max_steps = int(env.max_episode_length) + 5

    if True:  # inference mode: whole cell (reset writes inference tensors)
        for _ in range(max_steps):
            obs, _, dones, _ = wrapped.step(policy(obs))
            done = dones.bool() & active
            for i, nm in enumerate(names):
                reason = torch.where(done & tm.get_term(nm).bool() & (reason < 0), i, reason)
            live = active & ~done
            new = live & (cmd_term.steps_since == 0)
            struck |= new
            t_strike = torch.where(new, env.episode_length_buf.float() * env.step_dt, t_strike)
            inwin = live & cmd_term.win
            v = ball.data.root_link_lin_vel_w
            sp = torch.norm(v[:, :2], dim=1)
            better = inwin & (sp > peak)
            peak = torch.where(better, sp, peak)
            v_peak = torch.where(better[:, None], v, v_peak)
            k = torch.exp(-torch.sum((v[:, :2] - cmd) ** 2, dim=1))
            k_sum += torch.where(inwin, k, 0.0)
            k_cnt += inwin.float()
            active &= ~done
            if not active.any():
                break

    s = struck
    cmd_speed = torch.norm(cmd, dim=1)
    spd = torch.norm(v_peak[:, :2], dim=1)
    ang = torch.atan2(v_peak[:, 1], v_peak[:, 0]) - torch.atan2(cmd[:, 1], cmd[:, 0])
    head = torch.rad2deg(torch.abs(torch.atan2(torch.sin(ang), torch.cos(ang))))
    fell = names.index("fell_over") if "fell_over" in names else -2
    ended = ~active
    out = {
        "episodes": int(ended.sum()), "unfinished": int(active.sum()),
        "missed %": 100.0 * float((ended & ~s).sum()) / max(int(ended.sum()), 1),
        "fall_pre %": 100.0 * float((ended & ~s & (reason == fell)).sum()) / max(int(ended.sum()), 1),
        "fall_post %": 100.0 * float((ended & s & (reason == fell)).sum()) / max(int(ended.sum()), 1),
        "t_strike s": _pct(t_strike[s], 0.5),
        "spd_err med": _pct(torch.abs(spd - cmd_speed)[s], 0.5),
        "spd_err p90": _pct(torch.abs(spd - cmd_speed)[s], 0.9),
        "spd_ratio med": _pct((spd / cmd_speed)[s], 0.5),
        "head_err med": _pct(head[s], 0.5),
        "head_err p90": _pct(head[s], 0.9),
        "vz_peak med": _pct(v_peak[s, 2], 0.5),
        "kernel": float(k_sum[s].sum() / k_cnt[s].sum().clamp(min=1)),
        "cmd_speed mean": float(cmd_speed.mean()),
    }
    for i, nm in enumerate(names):
        out[f"end:{nm} %"] = 100.0 * float((ended & (reason == i)).sum()) / max(int(ended.sum()), 1)
    return out


def evaluate(cfg: Cfg) -> dict[str, dict[str, float]]:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    env_cfg = load_env_cfg(cfg.task, play=not cfg.dr)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    env_cfg.curriculum = {}
    agent_cfg = load_rl_cfg(cfg.task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(cfg.task) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=cfg.device)
    runner.load(cfg.checkpoint, load_cfg={"actor": True}, strict=True, map_location=cfg.device)
    policy = runner.get_inference_policy(device=cfg.device)

    cmd_term = env.command_manager.get_term(env.command_manager.active_terms[0])
    try:
        bank_term = env.event_manager.get_term_cfg("reset_from_bank")
    except ValueError:
        bank_term = None
    results = {}
    edges = cfg.bins
    for start in cfg.starts:
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            key = f"{start} {lo:g}-{hi:g}"
            results[key] = run_cell(env, wrapped, policy, cmd_term, bank_term, start,
                                    (lo, hi), cfg.seed)
            print(f"done {key}", flush=True)
    env.close()
    return results


def main() -> None:
    cfg = tyro.cli(Cfg)
    results = evaluate(cfg)
    print(f"\n{cfg.task}  {cfg.checkpoint}\n{cfg.num_envs} envs per cell, first episode per env, "
          f"{'train cfg (DR on)' if cfg.dr else 'play cfg (no DR)'}, deterministic actor, "
          f"seed {cfg.seed}")
    keys = list(next(iter(results.values())))
    width = max(len(k) for k in keys)
    print(" " * width + "".join(f"  {c:>14}" for c in results))
    for k in keys:
        print(f"{k:<{width}}" + "".join(f"  {results[c][k]:>14.3f}" for c in results))
    if cfg.out is not None:
        cfg.out.parent.mkdir(parents=True, exist_ok=True)
        cfg.out.write_text(json.dumps({"cfg": {k: str(v) for k, v in asdict(cfg).items()},
                                       "results": results}, indent=2))
        print(f"wrote {cfg.out}")


if __name__ == "__main__":
    main()
