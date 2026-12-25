"""THE agent — task-blind. Every Joga task trains with the same PPO.

Joga Table I is byte-identical to mjlab's stock G1 velocity runner
([512, 256, 128] ELU actor and critic, obs normalization, init std 1.0, 24
steps/env, 5 epochs x 4 minibatches, lr 1e-3 adaptive at KL 0.01, entropy
0.01, gamma 0.99, lambda 0.95, clip 0.2, value coef 1.0 clipped, grad norm
1.0), so this module reuses it rather than restating it (PLAN.md D1).

**A task does not own an agent.** ``joga_agent_cfg("<experiment>")`` is the
whole of a task's RL config; there is no ``rl_cfg.py`` under any task
(tests/test_registration.py enforces it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from rsl_rl.algorithms import PPO

from joga.core.two_player import P2, TwoPlayerVecEnv

__all__ = [
    "MAX_ITERATIONS", "SAVE_INTERVAL", "WANDB_PROJECT", "FrozenActor", "SelfPlayRunner",
    "TeacherPPO",
    "TeacherPPOCfg", "joga_agent_cfg",
]

MAX_ITERATIONS = 30_000
"""mjlab's G1 default. Past the latest curriculum stage in PLAN.md (18k) with margin;
a CLI override (`--agent.max-iterations`) sets the budget per run."""

SAVE_INTERVAL = 500
"""mjlab's 50 writes 600 checkpoints over a full run. ASSUMPTIONS.md."""

WANDB_PROJECT = "joga"

_NORMALIZER_EPS = 1e-2
"""rsl-rl ``EmpiricalNormalization`` default eps: (x - mean) / (std + eps)."""


def joga_agent_cfg(experiment_name: str, teacher: TeacherPPOCfg | None = None
                   ) -> RslRlOnPolicyRunnerCfg:
    """Table I PPO runner with the task's experiment name. ``teacher`` swaps the
    algorithm for ``TeacherPPO`` (same PPO hyperparameters plus the teacher
    regression and warm start); a task supplies only the values its obs layout
    fixes."""
    cfg = unitree_g1_ppo_runner_cfg()
    cfg.experiment_name = experiment_name
    cfg.max_iterations = MAX_ITERATIONS
    cfg.save_interval = SAVE_INTERVAL
    cfg.wandb_project = WANDB_PROJECT
    if teacher is not None:
        base = {k: getattr(cfg.algorithm, k) for k in RslRlPpoAlgorithmCfg.__dataclass_fields__
                if k != "class_name"}
        cfg.algorithm = TeacherPPOCfg(**{**base, **{
            k: getattr(teacher, k) for k in TeacherPPOCfg.__dataclass_fields__
            if k not in RslRlPpoAlgorithmCfg.__dataclass_fields__}})
    return cfg


@dataclass
class TeacherPPOCfg(RslRlPpoAlgorithmCfg):
    """PPO + regression of the actor's mean onto a teacher action (PLAN.md MS)."""

    class_name: str = "joga.core.rl:TeacherPPO"
    teacher_group: str = "teacher"
    """Obs group holding [teacher action (A), gate (1)] per step."""
    teacher_coef: float = 1.0
    """beta at iteration 0."""
    teacher_anneal_iters: int = 3000
    """beta falls linearly to 0 at this many updates; 0 disables the term."""
    teacher_epochs: int = 1
    """Passes over the rollout per update for the teacher term."""
    init_actor: str = ""
    """Skill checkpoint to warm-start the actor from ("" = random init)."""
    init_actor_columns: tuple[tuple[int, int, int], ...] = field(default_factory=tuple)
    """(src_start, src_stop, dst_start) column blocks of the first layer and the
    obs normalizer copied from ``init_actor``; other input columns start at 0."""
    norm_std_floor: tuple[tuple[str, int, int, float], ...] = field(default_factory=tuple)
    """(network "actor" | "critic", start, stop, floor): lower bound on the obs
    normalizer's std for those input columns."""
    reward_limit: float = float("inf")
    """Per-step reward is clamped to +-this before PPO sees it."""
    action_std_min: float = 0.0
    """Lower bound on every joint's action std."""


class TeacherPPO(PPO):
    """rsl-rl PPO plus, after every PPO update, ``teacher_epochs`` passes over the
    same rollout minimizing

        beta_k * sum_i gate_i ||mu(o_i) - a_T,i||^2 / max(sum_i gate_i, 1)

    with mu the actor's mean and (a_T, gate) read from obs group
    ``teacher_group``. For Gaussians with a shared std this is the KL to the
    teacher up to a constant factor 1 / (2 sigma^2). beta_k = teacher_coef x
    max(0, 1 - k / teacher_anneal_iters), k = updates so far (saved and restored
    with the checkpoint). A separate auxiliary phase rather than a term in the
    PPO loss, so rsl-rl's update stays untouched (mirrors PPG's auxiliary phase).

    ``init_actor`` copies a trained actor into the new one block by block
    (first-layer columns and normalizer stats per ``init_actor_columns``, hidden
    layers and the action std as is). The normalizer count is reset, so its
    first update re-estimates every column from the new task's states.

    ``norm_std_floor`` is for inputs that stay constant early in training and vary
    later: their running std would go to 0 and the normalizer would then blow them
    up. The floor is applied after every normalizer update, so checkpoints hold it.

    ``reward_limit`` guards against simulation blow-ups: one bad physics step gives
    squared-velocity penalties of ~1e14, which wrecks the value targets of the whole
    rollout. The task sets it above any reward of normal play.

    ``action_std_min`` keeps exploration alive: the std is raised to it after loading
    a checkpoint and after every update."""

    def __init__(self, *args, teacher_group: str = "teacher", teacher_coef: float = 1.0,
                 teacher_anneal_iters: int = 3000, teacher_epochs: int = 1,
                 init_actor: str = "", init_actor_columns=(),
                 norm_std_floor=(), reward_limit: float = float("inf"),
                 action_std_min: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_group = teacher_group
        self.teacher_coef = teacher_coef
        self.teacher_anneal_iters = teacher_anneal_iters
        self.teacher_epochs = teacher_epochs
        self.teacher_updates = 0
        self.norm_std_floor = norm_std_floor
        self.reward_limit = reward_limit
        self.action_std_min = action_std_min
        if init_actor:
            warm_start_actor(self._raw_actor, init_actor, init_actor_columns)

    def teacher_beta(self) -> float:
        if self.teacher_anneal_iters <= 0:
            return 0.0
        return self.teacher_coef * max(0.0, 1.0 - self.teacher_updates / self.teacher_anneal_iters)

    @torch.no_grad()
    def _floor_action_std(self) -> None:
        if self.action_std_min > 0.0:
            self._raw_actor.distribution.std_param.clamp_(min=self.action_std_min)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        rewards = rewards.clamp(-self.reward_limit, self.reward_limit)
        super().process_env_step(obs, rewards, dones, extras)  # updates both normalizers
        nets = {"actor": self._raw_actor, "critic": self._raw_critic}
        for net, a, b, floor in self.norm_std_floor:
            nets[net].obs_normalizer._std[:, a:b].clamp_(min=floor)

    def update(self) -> dict[str, float]:
        beta = self.teacher_beta()
        loss_dict = super().update()  # storage.clear() only rewinds the cursor
        loss_dict["teacher_beta"] = beta
        if beta > 0.0:
            mse_sum, gate_sum, n = 0.0, 0.0, 0
            for batch in self.storage.mini_batch_generator(self.num_mini_batches,
                                                          self.teacher_epochs):
                t = batch.observations[self.teacher_group]
                a_t, gate = t[:, :-1], t[:, -1]
                mu = self.actor(batch.observations)
                per = ((mu - a_t) ** 2).sum(dim=-1)
                loss = beta * (gate * per).sum() / gate.sum().clamp(min=1.0)
                self.optimizer.zero_grad()
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.optimizer.step()
                mse_sum += float((gate * per).sum() / gate.sum().clamp(min=1.0))
                gate_sum += float(gate.mean())
                n += 1
            loss_dict["teacher_mse"] = mse_sum / max(n, 1)
            loss_dict["teacher_gate"] = gate_sum / max(n, 1)
        self.teacher_updates += 1
        self._floor_action_std()
        return loss_dict

    def save(self) -> dict:
        d = super().save()
        d["teacher_updates"] = self.teacher_updates
        return d

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        self.teacher_updates = int(loaded_dict.get("teacher_updates", 0))
        out = super().load(loaded_dict, load_cfg, strict)
        self._floor_action_std()
        return out


class SelfPlayRunner(MjlabOnPolicyRunner):
    """One policy plays and learns from both robots of every world
    (``joga.core.two_player``): N worlds train as 2N agents. The inference policy
    takes the env's own observations (N worlds, groups ``actor`` and ``actor_p2``)
    and returns both robots' actions side by side, which is what ``play`` needs."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None,
                 device: str = "cpu") -> None:
        super().__init__(TwoPlayerVecEnv(env), train_cfg, log_dir, device)

    def get_inference_policy(self, device: str | None = None):
        policy = super().get_inference_policy(device)

        def both(obs) -> torch.Tensor:
            return torch.cat([policy({"actor": obs[g]}) for g in ("actor", "actor" + P2)], dim=1)
        return both


@torch.no_grad()
def warm_start_actor(actor: torch.nn.Module, checkpoint: str | Path,
                     columns: tuple[tuple[int, int, int], ...]) -> None:
    """Copy an rsl-rl actor (same hidden sizes) into ``actor`` whose input
    differs: first-layer weight columns and normalizer stats per ``columns``
    (src_start, src_stop, dst_start); new columns get weight 0, mean 0, std 1."""
    src = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    dst = actor.state_dict()
    first = "mlp.0.weight"
    out = {}
    for k, v in dst.items():
        if k == first:
            w = torch.zeros_like(v)
            for a, b, c in columns:
                w[:, c:c + b - a] = src[k][:, a:b]
            out[k] = w
        elif k.startswith("obs_normalizer.") and k != "obs_normalizer.count":
            fill = 0.0 if k.endswith("_mean") else 1.0
            x = torch.full_like(v, fill)
            for a, b, c in columns:
                x[..., c:c + b - a] = src[k][..., a:b]
            out[k] = x
        elif k == "obs_normalizer.count":
            out[k] = torch.zeros_like(v)
        else:
            if src[k].shape != v.shape:
                raise ValueError(f"warm start: {k} {tuple(src[k].shape)} -> {tuple(v.shape)}")
            out[k] = src[k].clone()
    actor.load_state_dict(out)


class FrozenActor(torch.nn.Module):
    """Deterministic actor (mean action) rebuilt from an rsl-rl checkpoint's
    ``actor_state_dict``: empirical obs normalizer, then an ELU MLP. Used to run
    a trained skill inside an env (the 1v1 opponent and the KL teacher), where
    the runner is not available. tests/test_frozen_actor.py checks it against
    the runner's inference policy."""

    def __init__(self, checkpoint: str | Path, device: str | torch.device = "cpu"):
        super().__init__()
        sd = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
        self.register_buffer("mean", sd["obs_normalizer._mean"].clone())
        self.register_buffer("std", sd["obs_normalizer._std"].clone())
        idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.")})
        layers: list[torch.nn.Module] = []
        for n, i in enumerate(idx):
            w = sd[f"mlp.{i}.weight"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(sd[f"mlp.{i}.bias"])
            layers.append(lin)
            if n < len(idx) - 1:
                layers.append(torch.nn.ELU())
        self.mlp = torch.nn.Sequential(*layers)
        self.obs_dim = int(self.mean.shape[-1])
        self.action_dim = layers[-1].out_features
        self.requires_grad_(False)
        self.eval()
        self.to(device)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp((obs - self.mean) / (self.std + _NORMALIZER_EPS))
