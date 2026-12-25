"""joga-term-probe — per-step reward terms and episode outcomes of checkpoints.

For each ``--checkpoint`` (a .pt from training; ``--checkpoint initial``
means a freshly initialized, untrained actor), builds ``--task`` with
``--num-envs`` envs and rolls out the deterministic policy (action = mean)
for ``--steps`` control steps, same ``--seed`` for every checkpoint.

Reported per checkpoint:
  <term>       mean over all (env, step) samples of the term's RAW value,
               i.e. mjlab's per-step reward rate divided by the term weight
               (so 1.0 is the best a Table II exp-term can give)
  episodes     episodes that ended during the probe (any termination)
  fell_over %  share of those ended by the fall termination; same for the
               other non-timeout terminations
  ep_len_s     mean length (s) of the episodes that ended
  cmd_speed    mean ||v_cmd,xy|| over all (env, step) samples (m/s)
  ball_speed   mean ||v_ball,xy|| (world, m/s)
  base_speed   mean ||v_pelvis,xy|| (world, m/s)
  ball_vel_err mean ||v_ball,xy - v_cmd,xy|| (m/s); a ball at rest scores
               cmd_speed here

Uses the training env cfg (DR on) unless ``--play``. Loading a checkpoint
restores the env's ``common_step_counter`` (mjlab ``MjlabOnPolicyRunner.load``),
so without ``--play`` curricula sit at that checkpoint's stage once any env
resets; commands sampled before that come from iteration 0. Episodes that had not
ended by the last step are not counted in the episode statistics, which
therefore under-represent long episodes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import tyro

__all__ = ["main"]

KIN = ("cmd_speed", "ball_speed", "base_speed", "ball_vel_err")


@dataclass
class Cfg:
    checkpoint: tuple[str, ...]
    task: str = "Joga-Dribble"
    num_envs: int = 1024
    steps: int = 1000
    seed: int = 0
    play: bool = False
    terms: tuple[str, ...] = ()
    """Reward terms to print; default all."""
    device: str = "cuda:0"


def probe(cfg: Cfg, checkpoint: str) -> dict[str, float]:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    env_cfg = load_env_cfg(cfg.task, play=cfg.play)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    agent_cfg = load_rl_cfg(cfg.task)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(cfg.task) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=cfg.device)
    if checkpoint != "initial":
        runner.load(checkpoint, load_cfg={"actor": True}, strict=True,
                    map_location=cfg.device)
    policy = runner.get_inference_policy(device=cfg.device)

    rm, tm = env.reward_manager, env.termination_manager
    names = rm.active_terms
    weights = torch.tensor([rm.get_term_cfg(n).weight for n in names], device=cfg.device)
    term_sum = torch.zeros(len(names), device=cfg.device)
    ends = {n: 0 for n in tm.active_terms}
    ended, ended_len = 0, 0.0
    robot, ball = env.scene["robot"], env.scene["ball"]
    cmd_term = env.command_manager.get_term(env.command_manager.active_terms[0])
    kin = dict.fromkeys(KIN, 0.0)

    obs = wrapped.get_observations()
    with torch.inference_mode():
        for _ in range(cfg.steps):
            length_before = env.episode_length_buf.clone()
            obs, _, dones, _ = wrapped.step(policy(obs))
            term_sum += (rm._step_reward / weights).sum(dim=0)
            cmd = cmd_term.command[:, :2]
            v_ball = ball.data.root_link_lin_vel_w[:, :2]
            kin["cmd_speed"] += float(torch.norm(cmd, dim=1).sum())
            kin["ball_speed"] += float(torch.norm(v_ball, dim=1).sum())
            kin["base_speed"] += float(torch.norm(robot.data.root_link_lin_vel_w[:, :2], dim=1).sum())
            kin["ball_vel_err"] += float(torch.norm(v_ball - cmd, dim=1).sum())
            done = dones.bool()
            if done.any():
                ended += int(done.sum())
                ended_len += float((length_before[done] + 1).sum()) * env.step_dt
                for n in ends:
                    ends[n] += int(tm.get_term(n)[done].sum())
    env.close()

    n_samples = cfg.num_envs * cfg.steps
    out = {n: float(v) / n_samples for n, v in zip(names, term_sum, strict=True)}
    out.update({k: v / n_samples for k, v in kin.items()})
    out["episodes"] = ended
    out["ep_len_s"] = ended_len / max(ended, 1)
    for n, c in ends.items():
        out[f"end:{n} %"] = 100.0 * c / max(ended, 1)
    return out


def main() -> None:
    cfg = tyro.cli(Cfg)
    results = {ck: probe(cfg, ck) for ck in cfg.checkpoint}
    keys = [k for k in next(iter(results.values())) if not cfg.terms or k in cfg.terms
            or k in ("episodes", "ep_len_s", *KIN) or k.startswith("end:")]
    print(f"{cfg.task}, {cfg.num_envs} envs x {cfg.steps} steps, seed {cfg.seed}, "
          f"{'play' if cfg.play else 'train'} cfg, deterministic actor")
    width = max(len(k) for k in keys)
    print(" " * width + "".join(f"  {ck.split('/')[-1]:>14}" for ck in results))
    for k in keys:
        print(f"{k:<{width}}" + "".join(f"  {results[ck][k]:>14.4f}" for ck in results))


if __name__ == "__main__":
    main()
