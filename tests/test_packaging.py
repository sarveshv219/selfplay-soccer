"""Packaging contracts that an editable dev loop cannot see. No GPU, no data."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text())


def test_every_import_order_registers_all_tasks():
    """MJLab discovery runs inside ``import mjlab`` and imports joga.registration.
    If a joga submodule that uses mjlab is imported first, discovery re-enters
    it half-initialized and the task silently does not register. joga/__init__
    imports mjlab first to rule that out; this checks it from several entry
    modules, each in a fresh interpreter. Only the data-dependent -Dsc rows
    may skip (their state bank may not exist yet)."""
    for first in ("joga.assets.ball", "joga.core.registry", "joga.tasks.dribble.env_cfg",
                  "joga.cli.smoke", "mjlab"):
        code = (f"import {first}; from mjlab.tasks.registry import list_tasks; "
                "import joga.registration as r; "
                "assert all(k.endswith('-Dsc') for k in r.SKIP_REASON), r.SKIP_REASON; "
                "assert {'Joga-Dribble', 'Joga-Shoot'} <= set(list_tasks()), list_tasks()")
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert res.returncode == 0, f"first import {first}:\n{res.stderr[-2000:]}"


def test_mjlab_entry_point_targets_registration_module():
    assert PYPROJECT["project"]["entry-points"]["mjlab.tasks"] == {
        "joga": "joga.registration"
    }


def test_entry_points_resolve():
    """Declared console scripts must import."""
    for entry in PYPROJECT["project"]["scripts"].values():
        module, func = entry.split(":")
        subprocess.run(
            [sys.executable, "-c", f"import {module}; assert callable({module}.{func})"],
            check=True, capture_output=True,
        )


def test_console_scripts_are_cli_modules():
    """Executables live in joga.cli and nowhere else."""
    for name, entry in PYPROJECT["project"]["scripts"].items():
        assert name.startswith("joga-"), name
        assert entry.startswith("joga.cli."), entry


def test_requires_python_floor():
    """tomllib (used here and by tooling) is 3.11+."""
    assert PYPROJECT["project"]["requires-python"].startswith(">=3.11")
