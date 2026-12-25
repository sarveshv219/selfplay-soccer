"""Discovery is a contract: it never raises, and it says why a task is missing.

Needs no GPU and no generated data — a fresh checkout must pass, with
SKIP_REASON carrying the explanation instead of a traceback.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from mjlab.tasks.registry import list_tasks

import joga
import joga.tasks.dribble
import joga.tasks.match
import joga.tasks.strike

TASK_MODULES = (joga.tasks.dribble, joga.tasks.match, joga.tasks.strike)


@pytest.mark.parametrize("mod", TASK_MODULES, ids=lambda m: m.__name__)
def test_skip_reason_is_a_mapping(mod):
    assert isinstance(mod.SKIP_REASON, dict)
    assert all(isinstance(k, str) and isinstance(v, str)
               for k, v in mod.SKIP_REASON.items())


@pytest.mark.parametrize("mod", TASK_MODULES, ids=lambda m: m.__name__)
def test_registered_and_skipped_partition_the_table(mod):
    """Every declared task either registered or has a reason. No third state."""
    registered = set(list_tasks())
    for task_id, *_ in mod._TASKS:
        assert (task_id in registered) ^ (task_id in mod.SKIP_REASON), task_id


def test_every_task_module_is_wired_into_registration():
    """A task package that registration.py forgets is silently undiscoverable."""
    import joga.registration

    tasks = Path(joga.__file__).parent / "tasks"
    packages = {p.parent.name for p in tasks.glob("*/__init__.py")}
    assert packages == {m.__name__.rsplit(".", 1)[1] for m in TASK_MODULES}
    expected = {k: v for m in TASK_MODULES for k, v in m.SKIP_REASON.items()}
    assert joga.registration.SKIP_REASON == expected


def test_missing_data_skips_only_its_row(monkeypatch):
    from joga.core import registry

    registered: list[str] = []
    monkeypatch.setattr(
        registry, "register_mjlab_task",
        lambda **kwargs: registered.append(kwargs["task_id"]),
    )

    def missing(*, play: bool = False):
        del play
        raise FileNotFoundError("state bank absent")

    def ready(*, play: bool = False):
        return {"play": play}

    skipped = registry.register_all((
        ("Joga-Missing", missing, lambda: object()),
        ("Joga-Ready", ready, lambda: object()),
    ))
    assert registered == ["Joga-Ready"]
    assert skipped == {"Joga-Missing": "FileNotFoundError: state bank absent"}


def test_agents_live_only_in_core():
    """A task picks the agent; it never declares PPO."""
    tasks = Path(joga.__file__).parent / "tasks"
    assert not list(tasks.rglob("rl_cfg.py"))


def test_agent_is_table_one():
    """Joga Table I, value by value — guards against mjlab changing its G1 default."""
    from joga.core.rl import joga_agent_cfg

    cfg = joga_agent_cfg("x")
    alg = cfg.algorithm
    assert cfg.actor.hidden_dims == cfg.critic.hidden_dims == (512, 256, 128)
    assert cfg.actor.activation == cfg.critic.activation == "elu"
    assert cfg.actor.obs_normalization and cfg.critic.obs_normalization
    assert cfg.actor.distribution_cfg["init_std"] == 1.0
    assert cfg.num_steps_per_env == 24
    assert (alg.num_learning_epochs, alg.num_mini_batches) == (5, 4)
    assert (alg.learning_rate, alg.schedule, alg.desired_kl) == (1e-3, "adaptive", 0.01)
    assert (alg.entropy_coef, alg.gamma, alg.lam, alg.clip_param) == (0.01, 0.99, 0.95, 0.2)
    assert (alg.value_loss_coef, alg.use_clipped_value_loss, alg.max_grad_norm) == (1.0, True, 1.0)
