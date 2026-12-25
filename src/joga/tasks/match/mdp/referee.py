"""Mid-episode restarts (PLAN.md §4 MS, ASSUMPTIONS A32): play goes on after a
goal, a ball out of play or an opponent fall, as in a real match. Only the
learner falling (terminal) or the time limit (truncation) ends an episode.

Why. With episode-ending goals, every positive per-step reward the learner
would still have collected is forfeited by scoring, and the opponent falling
(a truncation at 0) ended the attack for free. MS-c v1 (2026-12-13) converged
to exactly that: 89% of episodes ended with the rule bot fallen in front of
the learner's goal, 0.8% with a learner goal (notes/MS.md). Restarting inside
the episode makes the per-step terms independent of the score.

Runs as a ``"step"`` event: after rewards (so the goal reward of this step is
already paid) and before the env's single ``sim.forward()`` (so the state
written here is what this step's observations see). Envs that end this step
(``env.reset_buf``) are left to the normal reset.

  goal              -> kickoff: the ``kickoff`` reset events re-run on those
                       envs (same distribution as the episode start); both
                       selectors and possession restart; every obs history of
                       the env is cleared (backfilled by the next frame); the
                       approach shaping skips one step; the opponent's action
                       term is reset.
  ball out          -> free kick (``FreeKick``) for the robot that did not touch the
                       ball last: ball at rest just inside the line where it went
                       out, that robot standing behind it facing the goal it
                       attacks and in possession, the other one at least
                       ``distance`` away. A kickoff instead when nobody touched
                       the ball or no opponent is on the pitch.
  a robot in        -> respawn: its ``respawn`` reset events re-run for that robot
  ``players`` fell     only, redrawn up to ``tries`` times until it is ``clearance``
                       metres from the other robot and the ball; its selector,
                       action term, shaping and observation histories reset.

``players`` is the opponent alone against the rule bot (the learner's fall ends the
episode) and both robots in self-play, where a fall ends nobody's trajectory
(``joga.core.two_player``).

Per-episode counts (goals for / against, ball outs, respawns) are written to
``env.extras["log"]`` as ``Episode_Restarts/<name>`` when the env resets.

In self-play ``falls`` is player one's and ``falls_p2`` player two's.

Every step also logs ``Match/<event>_<opp|solo>``: the events of this step per
env with (``opp``) or without (``solo``) an opponent, scaled to a full episode
(x ``max_episode_length``). The runner averages it over the iteration, so it
reads as events per 20 s of play, whatever the episode lengths. 0 when no env is
in that split. An absent opponent (``mdp.presence``) is never respawned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

from joga.core.two_player import PLAYER_TWO
from joga.tasks.match.mdp.possession import ME, NOBODY
from joga.tasks.match.mdp.presence import opponent_present
from joga.tasks.match.mdp.terminations import ball_out, goal_scored

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg

__all__ = ["COUNTS", "FreeKick", "Respawn", "Referee"]

COUNTS = ("goals_for", "goals_against", "ball_out", "opp_respawns")


@dataclass(frozen=True)
class Respawn:
    """What to reset for one robot that respawns after a fall."""

    events: tuple[str, ...]
    """Its reset events, in order."""
    selector: str
    action: str
    obs_groups: tuple[str, ...]


@dataclass(frozen=True)
class FreeKick:
    """Where things go when the ball is out (metres)."""

    touch_inset: float
    """Ball to the touchline."""
    goal_inset: float
    """Ball to the goal line: room for the taker between the ball and the goal."""
    taker: float
    """Taker behind the ball, on the line from the attacked goal."""
    distance: float
    """The other robot is moved to this far from the ball if it is closer."""
    spawn_z: float
    """Ball centre height."""
    events: dict[str, tuple[str, ...]]
    """Robot -> its reset events that put it standing at rest."""
    actions: dict[str, str]
    """Robot -> its action term."""


class Referee(ManagerTermBase):
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        n, dev = env.num_envs, env.device
        self.counts = {k: torch.zeros(n, device=dev) for k in COUNTS}
        self.fired = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in COUNTS}
        """This step's restarts (for evaluation scripts)."""

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        log = self._env.extras.get("log")
        if log is not None and not isinstance(ids, slice) and len(ids) > 0:
            for k, v in self.counts.items():
                log[f"Episode_Restarts/{k}"] = float(v[ids].mean())
        for v in self.counts.values():
            v[ids] = 0.0

    # -- helpers ----------------------------------------------------------

    def _run(self, names: tuple[str, ...], env_ids: torch.Tensor) -> None:
        em = self._env.event_manager
        for name in names:
            t = em.get_term_cfg(name)
            t.func(self._env, env_ids, **t.params)

    def _xy(self, entity: str, env_ids: torch.Tensor) -> torch.Tensor:
        """Root xy from qpos (fresh after this step's writes, unlike body data)."""
        e = self._env.scene[entity]
        return e.data.data.qpos[env_ids][:, e.data.indexing.free_joint_q_adr[:2]]

    def _clear_history(self, groups: tuple[str, ...] | None, env_ids: torch.Tensor) -> None:
        om = self._env.observation_manager
        if groups is None:
            om.reset(env_ids)
            return
        # Per-group history reset (mjlab has no public per-group API); the next
        # append backfills the cleared rows with the first new frame.
        for g in groups:
            for buf in om._group_obs_term_history_buffer[g].values():
                buf.reset(batch_ids=env_ids)

    def _reset_action(self, name: str, env_ids: torch.Tensor) -> None:
        """Clear one action term and its columns of the action history."""
        am = self._env.action_manager
        am.get_term(name).reset(env_ids)
        i = am.active_terms.index(name)
        a = sum(am.action_term_dim[:i])
        for buf in (am.action, am.prev_action, am.prev_prev_action):
            buf[env_ids, a:a + am.action_term_dim[i]] = 0.0

    def _write_xy(self, entity: str, env_ids: torch.Tensor, xy: torch.Tensor,
                  yaw: torch.Tensor | None = None) -> None:
        """Move a robot's root in the plane; with ``yaw`` also stand it upright."""
        e = self._env.scene[entity]
        pose = e.data.data.qpos[env_ids][:, e.data.indexing.free_joint_q_adr].clone()
        pose[:, :2] = xy
        if yaw is not None:
            pose[:, 3:] = 0.0
            pose[:, 3], pose[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        e.write_root_link_pose_to_sim(pose, env_ids=env_ids)

    def _free_kick(self, env_ids: torch.Tensor, taker: str, other: str, sign: int, ball: str,
                   goal_line_x: float, touch_line_y: float, fk: FreeKick) -> None:
        """Put the ball back for ``taker``, who attacks the goal at ``sign`` x. A ball
        over the goal line that ``taker`` attacks is a corner: otherwise the spot
        would be right in front of the open goal."""
        if len(env_ids) == 0:
            return
        b, n, dev = self._env.scene[ball], len(env_ids), self._env.device
        p = b.data.root_link_pos_w[env_ids, :2]
        x_max, y_max = goal_line_x - fk.goal_inset, touch_line_y - fk.touch_inset
        corner = sign * p[:, 0] > goal_line_x
        side = torch.where(p[:, 1] >= 0, 1.0, -1.0)
        spot = torch.stack([p[:, 0].clamp(-x_max, x_max),
                            torch.where(corner, side * y_max, p[:, 1].clamp(-y_max, y_max))], 1)
        pose = torch.zeros(n, 7, device=dev)
        pose[:, :2], pose[:, 2], pose[:, 3] = spot, fk.spawn_z, 1.0
        b.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        b.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)

        goal = torch.tensor([sign * goal_line_x, 0.0], device=dev)
        u = torch.nn.functional.normalize(goal - spot, dim=1)
        self._run(fk.events[taker], env_ids)
        self._write_xy(taker, env_ids, spot - fk.taker * u, torch.atan2(u[:, 1], u[:, 0]))
        near = (self._xy(other, env_ids) - spot).norm(dim=1) < fk.distance
        self._write_xy(other, env_ids[near], (spot + fk.distance * u)[near])

    def _restart_shaping(self, term: str, robot: str | None, env_ids: torch.Tensor) -> None:
        """Skip one step of the approach shaping for ``robot`` (None: both)."""
        env = self._env
        if robot in (None, self._learner):
            env.reward_manager.get_term_cfg(term).func.restart(env_ids)
        if self._self_play and robot != self._learner:
            two = env.event_manager.get_term_cfg(PLAYER_TWO).func
            two.rewards.get_term_cfg(term).func.restart(env_ids)

    def _log_rates(self, present: torch.Tensor, fallen: dict[str, torch.Tensor]) -> None:
        env = self._env
        events = {"goals_for": self.fired["goals_for"],
                  "goals_against": self.fired["goals_against"],
                  "ball_out": self.fired["ball_out"],
                  "falls": env.termination_manager.terminated}
        if self._self_play:
            events["falls"] = fallen[self._learner]
            events["falls_p2"] = next(v for k, v in fallen.items() if k != self._learner)
        for split, mask in (("opp", present), ("solo", ~present)):
            n = mask.sum().clamp(min=1)
            for k, v in events.items():
                env.extras["log"][f"Match/{k}_{split}"] = \
                    (v & mask).sum() / n * env.max_episode_length

    # -- step -------------------------------------------------------------

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                 goal_kw: dict, out_kw: dict, fall_angle: float, opp: str, learner: str,
                 ball: str, kickoff: tuple[str, ...], players: dict[str, Respawn],
                 selectors: tuple[str, ...], possession: tuple[str, ...],
                 approach: str, clearance: float, tries: int, presence: str,
                 free_kick: FreeKick) -> None:
        del env_ids  # step events get None: all envs
        self._learner, self._self_play = learner, learner in players
        ending = env.reset_buf.bool()
        present = opponent_present(env, presence)
        gf = goal_scored(env, +1, **goal_kw) & ~ending
        ga = goal_scored(env, -1, **goal_kw) & ~ending
        out = ball_out(env, **out_kw) & ~gf & ~ga & ~ending
        fallen = {p: envs_mdp.bad_orientation(env, fall_angle, SceneEntityCfg(p)) & present
                  for p in players}
        last = env.command_manager.get_term(possession[0]).last  # seen from the learner
        award = out & present & (last != NOBODY)
        takes = {opp: award & (last == ME), learner: award & (last != ME)}
        kick = gf | ga | (out & ~award)
        # A kickoff, a free kick or the episode's reset re-places a fallen robot anyway.
        fell = {p: f & ~kick & ~ending & ~takes[p] for p, f in fallen.items()}
        for k, m in zip(COUNTS, (gf, ga, out, fell[opp]), strict=True):
            self.fired[k] = m
            self.counts[k] += m.float()
        self._log_rates(present, fallen)

        ids = kick.nonzero().flatten()
        if len(ids) > 0:
            self._run(kickoff, ids)
            for s in selectors:
                env.command_manager.get_term(s).restart(ids)
            for p in possession:
                env.command_manager.get_term(p).restart(ids)
            self._restart_shaping(approach, None, ids)
            for p in players.values():
                self._reset_action(p.action, ids)
            self._clear_history(None, ids)

        for taker, other, sign in ((learner, opp, +1), (opp, learner, -1)):
            ids = takes[taker].nonzero().flatten()
            if len(ids) == 0:
                continue
            self._free_kick(ids, taker, other, sign, ball, out_kw["goal_line_x"],
                            out_kw["touch_line_y"], free_kick)
            for s in selectors:
                env.command_manager.get_term(s).restart(ids)
            for p in possession:
                env.command_manager.get_term(p).award(ids, taker)
            self._restart_shaping(approach, None, ids)
            self._reset_action(free_kick.actions[taker], ids)
            self._clear_history(None, ids)

        for name, p in players.items():
            ids = fell[name].nonzero().flatten()
            if len(ids) == 0:
                continue
            other = learner if name == opp else opp
            todo = ids
            for _ in range(tries):
                self._run(p.events, todo)
                o = self._xy(name, todo)
                near = ((o - self._xy(other, todo)).norm(dim=1) < clearance) | \
                       ((o - self._xy(ball, todo)).norm(dim=1) < clearance)
                todo = todo[near]
                if len(todo) == 0:
                    break
            env.command_manager.get_term(p.selector).restart(ids)
            self._reset_action(p.action, ids)
            if self._self_play:
                self._restart_shaping(approach, name, ids)
            self._clear_history(p.obs_groups, ids)
