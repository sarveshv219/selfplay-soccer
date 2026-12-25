"""Two learning players in one env, seen by the trainer as two envs (PLAN.md §4 MS).

mjlab's env has one reward and one set of endings per world. Here one policy
plays both robots of a world and learns from both, so the second robot needs its
own reward and its own rows in the rollout:

- ``mirror_term`` / ``mirror_params`` turn a term written for player one into the
  same term for player two, by swapping entity, sensor and command names and
  flipping the side of the field.
- ``PlayerTwo`` is a "step" event that holds player two's ``RewardManager``. It must come before any event that moves the robots, so that it
  reads the same state as the env's own rewards.
- ``TwoPlayerVecEnv`` shows N worlds as 2N agents: rows 0..N-1 are player one,
  N..2N-1 player two of the same worlds. Only the world's time limit ends a
  trajectory, for both. A fall costs its penalty and play goes on from the respawn:
  when it ended the faller's trajectory, v6 learned to fall just before conceding,
  which swapped the goal's charge for the smaller fall penalty (notes/MS.md).

Contract with the env cfg: observation groups ``<g>`` and ``<g>_p2`` with the same
layout, two action terms of equal width in player order, the event ``PLAYER_TWO``,
and no env termination other than the time limit.
"""

from __future__ import annotations

import inspect
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.reward_manager import RewardManager, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from tensordict import TensorDict

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg

__all__ = ["P2", "PLAYER_TWO", "PlayerTwo", "TwoPlayerVecEnv", "mirror_params", "mirror_term"]

P2 = "_p2"
"""Suffix of player two's observation groups."""
PLAYER_TWO = "player_two"

_SIDE_PARAMS = ("attack_sign", "side")


def mirror_params(func: Any, params: dict, names: dict[str, str]) -> dict:
    """``params`` of ``func`` for the other player. ``names`` maps every entity,
    sensor, command and action name that differs; applied to strings, to
    ``<entity>/...`` prefixes and to ``SceneEntityCfg`` names, including the ones
    ``func`` would take from its own defaults."""
    call = func.__call__ if inspect.isclass(func) else func
    defaults = {k: p.default for k, p in inspect.signature(call).parameters.items()
                if isinstance(p.default, SceneEntityCfg)}
    out = {}
    for k, v in {**defaults, **params}.items():
        v = deepcopy(v)
        if k in _SIDE_PARAMS:
            v = -v
        elif isinstance(v, SceneEntityCfg):
            v.name = names.get(v.name, v.name)
        elif isinstance(v, str):
            head, sep, tail = v.partition("/")
            v = names.get(head, head) + sep + tail
        out[k] = v
    return out


def mirror_term(term: Any, names: dict[str, str]) -> Any:
    """Any manager term cfg with ``func`` and ``params``, for the other player."""
    return replace(term, params=mirror_params(term.func, term.params, names))


class PlayerTwo(ManagerTermBase):
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self._cfg = cfg
        self._rewards: RewardManager | None = None
        self.reward = torch.zeros(env.num_envs, device=env.device)

    @property
    def rewards(self) -> RewardManager:
        """Built on first use: events are created before the env's other managers."""
        if self._rewards is None:
            self._rewards = RewardManager(self._cfg.params["rewards"], self._env,
                                          scale_by_dt=self._env.cfg.scale_rewards_by_dt)
        return self._rewards

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if self._rewards is not None:
            self._rewards.reset(env_ids)

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                 rewards: dict[str, RewardTermCfg]) -> None:
        del env_ids, rewards
        self.reward = self.rewards.compute(dt=env.step_dt).clone()


class TwoPlayerVecEnv(RslRlVecEnvWrapper):
    def __init__(self, env: RslRlVecEnvWrapper):
        # ``env`` is already wrapped and reset; only the shapes change here.
        self.env = env.env
        self.clip_actions = env.clip_actions
        self.device = env.device
        self.max_episode_length = env.max_episode_length
        self.num_worlds = env.num_envs
        self.num_envs = 2 * env.num_envs
        dims = self.unwrapped.action_manager.action_term_dim
        assert len(dims) == 2 and dims[0] == dims[1], dims
        assert self.unwrapped.termination_manager.active_terms == ["time_out"]
        self.num_actions = dims[0]
        self._two: PlayerTwo = self.unwrapped.event_manager.get_term_cfg(PLAYER_TWO).func

    def _stack(self, obs: dict) -> TensorDict:
        return TensorDict({g: torch.cat([obs[g], obs[g + P2]]) for g in obs if g + P2 in obs},
                          batch_size=[self.num_envs])

    def get_observations(self) -> TensorDict:
        return self._stack(self.unwrapped.observation_manager.compute())

    def reset(self) -> tuple[TensorDict, dict]:
        obs, extras = self.env.reset()
        return self._stack(obs), extras

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        n = self.num_worlds
        obs, rew, _, truncated, extras = self.env.step(torch.cat([actions[:n], actions[n:]], 1))
        time_up = truncated.repeat(2)
        if not self.cfg.is_finite_horizon:
            extras["time_outs"] = time_up
        return (self._stack(obs), torch.cat([rew, self._two.reward]),
                time_up.long(), extras)
