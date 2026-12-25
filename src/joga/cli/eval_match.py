"""joga-eval-match — 1v1 episodes in Joga-Match, first episode per env (PLAN.md MS-b/c).

Design. One env build (play cfg by default: no DR, no pushes, no obs noise).
The learner is either a checkpoint's deterministic actor (``--checkpoint``)
or passive (zero action = hold the default pose). The opponent is the rule
bot (frozen dribble + shoot under its ``SkillSelector``). For each cell of the
selector sweep (``--shoot-dist`` x ``--dribble-speed`` x ``--shoot-speed``, the
opponent's selector cfg edited in place; a dribble speed pins the opponent's
per-kickoff speed range to that value), all envs are reset together with the
same ``--seed`` and run until each env's FIRST episode ends.

Play continues after goals, balls out and opponent falls (``mdp.Referee``); an
episode ends only when the learner falls or at the time limit.

Per episode (one per env):
  end reason     fell_over (learner fell) or time_out (the time limit)
  goals for / against, ball outs, opponent respawns   referee restarts, counted
  shots          rule-bot DRIBBLE -> SHOOT switches
  kicks          rule-bot kicks detected in SHOOT (foot touch + ball xy speed
                 > 0.7 x shoot speed, the strike skill's definition, A27)
  touched        the rule bot's foot touched the ball at least once
                 (possession tracker's last toucher became the opponent)
  t_touch        time of that first touch (s)
  t_first_against  time of the first goal against (s)
  length         control steps until the episode ended, x step_dt (s)

Reported per cell (over the episodes in it): % of episodes per end reason,
mean goals for / against, ball outs, respawns, shots and kicks per episode,
kicks / shots, % of episodes with >= 1 goal against, % touched, median
t_touch and t_first_against, mean length.

Limits: a passive learner is not a defender, so goals against measure the
rule bot's attack against a statue (MS-b), not its strength. Selector events
on the step an episode ends are not seen (the env has already reset).
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro

__all__ = ["main"]


@dataclass
class Cfg:
    task: str = "Joga-Match"
    checkpoint: str | None = None
    """Learner checkpoint; None = passive learner (zero action)."""
    num_envs: int = 1024
    shoot_dist: tuple[float, ...] = (2.0,)
    dribble_speed: tuple[float, ...] = ()
    """Pin the opponent's dribble speed per cell; empty = its configured range."""
    shoot_speed: tuple[float, ...] = (8.0,)
    drop_terminations: tuple[str, ...] = ()
    """Termination terms removed for this eval (e.g. fell_over for a passive learner)."""
    opponent_prob: float = 1.0
    """Fraction of envs with an opponent (0 = the learner plays alone)."""
    dr: bool = False
    seed: int = 0
    out: Path | None = None
    device: str = "cuda:0"


def _pct(x: torch.Tensor, q: float) -> float:
    return float(torch.quantile(x.float(), q)) if len(x) else math.nan


@torch.inference_mode()
def run_cell(env, wrapped, policy, seed: int) -> dict[str, float]:
    from joga.tasks.match.mdp import COUNTS, SHOOT
    from joga.tasks.match.mdp.possession import THEM

    n, dev = env.num_envs, env.device
    sel = env.command_manager.get_term("opp_skill")
    pos = env.command_manager.get_term("possession")
    ref = env.event_manager.get_term_cfg("referee").func
    tm = env.termination_manager
    names = list(tm.active_terms)
    torch.manual_seed(seed)
    obs, _ = wrapped.reset()
    active = torch.ones(n, dtype=torch.bool, device=dev)
    reason = torch.full((n,), -1, dtype=torch.long, device=dev)
    length = torch.zeros(n, device=dev)
    counts = {k: torch.zeros(n, device=dev) for k in COUNTS}
    shots = torch.zeros(n, device=dev)
    kicks = torch.zeros(n, device=dev)
    touched = torch.zeros(n, dtype=torch.bool, device=dev)
    t_touch = torch.full((n,), math.nan, device=dev)
    t_against = torch.full((n,), math.nan, device=dev)
    for _ in range(int(env.max_episode_length) + 5):
        t = env.episode_length_buf.float() * env.step_dt  # before the step
        obs, _, dones, _ = wrapped.step(policy(obs))
        done = dones.bool() & active
        for i, nm in enumerate(names):
            reason = torch.where(done & tm.get_term(nm).bool() & (reason < 0), i, reason)
        length += active.float() * env.step_dt  # includes the ending step
        for k in COUNTS:
            counts[k] += (active & ref.fired[k]).float()
        first_ga = active & ref.fired["goals_against"] & t_against.isnan()
        t_against = torch.where(first_ga, t + env.step_dt, t_against)
        live = active & ~done
        t = env.episode_length_buf.float() * env.step_dt
        shots += (live & sel.switched & (sel.mode == SHOOT)).float()
        kicks += (live & (sel.mode == SHOOT) & (sel.kick_age == 0)).float()
        first = live & ~touched & (pos.last == THEM)
        t_touch = torch.where(first, t, t_touch)
        touched |= first
        active &= ~done
        if not active.any():
            break
    ended = ~active
    m = max(int(ended.sum()), 1)
    out = {
        "episodes": int(ended.sum()), "unfinished": int(active.sum()),
        **{f"end:{nm} %": 100.0 * float((ended & (reason == i)).sum()) / m
           for i, nm in enumerate(names)},
        **{f"{k} / ep": float(counts[k][ended].mean()) for k in COUNTS},
        ">=1 goal against %": 100.0 * float((ended & (counts["goals_against"] > 0)).sum()) / m,
        "shots / ep": float(shots[ended].mean()),
        "kicks / ep": float(kicks[ended].mean()),
        "kicks / shot": float(kicks[ended].sum() / shots[ended].sum().clamp(min=1)),
        "touched %": 100.0 * float((ended & touched).sum()) / m,
        "t_touch med s": _pct(t_touch[ended & touched], 0.5),
        "t_first_against med s": _pct(t_against[ended & ~t_against.isnan()], 0.5),
        "length mean s": float(length[ended].mean()),
    }
    return out


def evaluate(cfg: Cfg) -> dict[str, dict[str, float]]:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    env_cfg = load_env_cfg(cfg.task, play=not cfg.dr)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    env_cfg.curriculum = {}
    env_cfg.events["opp_presence"].params["prob"] = cfg.opponent_prob
    for name in cfg.drop_terminations:
        env_cfg.terminations.pop(name)
        for r in [k for k, t in env_cfg.rewards.items() if t.params.get("term_name") == name]:
            env_cfg.rewards.pop(r)  # rewards reading the dropped term (e.g. "fell")
    agent_cfg = load_rl_cfg(cfg.task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if cfg.checkpoint is None:
        def policy(obs):
            return torch.zeros(env.num_envs, env.action_manager.total_action_dim,
                               device=env.device)
    else:
        runner_cls = load_runner_cls(cfg.task) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device=cfg.device)
        runner.load(cfg.checkpoint, load_cfg={"actor": True}, strict=True,
                    map_location=cfg.device)
        policy = runner.get_inference_policy(device=cfg.device)

    sel_cfg = env.command_manager.get_term("opp_skill").cfg
    results = {}
    speeds = [(v, v) for v in cfg.dribble_speed] or [sel_cfg.dribble_speed_range]
    for d, vd, vs in itertools.product(cfg.shoot_dist, speeds, cfg.shoot_speed):
        sel_cfg.shoot_dist, sel_cfg.dribble_speed_range, sel_cfg.shoot_speed = d, vd, vs
        key = f"D{d:g} vd{vd[0]:g}-{vd[1]:g} vs{vs:g}"
        results[key] = run_cell(env, wrapped, policy, cfg.seed)
        print(f"done {key}", flush=True)
    env.close()
    return results


def main() -> None:
    cfg = tyro.cli(Cfg)
    results = evaluate(cfg)
    learner = cfg.checkpoint or "passive learner (zero action)"
    print(f"\n{cfg.task}  learner: {learner}\n{cfg.num_envs} envs per cell, first episode "
          f"per env, {'train cfg (DR on)' if cfg.dr else 'play cfg (no DR)'}, seed {cfg.seed}, "
          f"opponent in {cfg.opponent_prob:.0%} of envs, "
          f"dropped terminations: {list(cfg.drop_terminations) or 'none'}")
    keys = list(next(iter(results.values())))
    width = max(len(k) for k in keys)
    print(" " * width + "".join(f"  {c:>18}" for c in results))
    for k in keys:
        print(f"{k:<{width}}" + "".join(f"  {results[c][k]:>18.3f}" for c in results))
    if cfg.out is not None:
        cfg.out.parent.mkdir(parents=True, exist_ok=True)
        cfg.out.write_text(json.dumps({"cfg": {k: str(v) for k, v in asdict(cfg).items()},
                                       "results": results}, indent=2))
        print(f"wrote {cfg.out}")


if __name__ == "__main__":
    main()
