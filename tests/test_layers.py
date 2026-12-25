"""Layer contract, checked on the source text (no imports, no GPU).

- ``core`` never imports ``joga.assets`` or ``joga.tasks``.
- ``core`` never names a skill: the ball is shared, strike/dribble/shoot and
  the DSC state bank are not (PLAN.md D4). "pass" is not in the pattern
  because it is a Python keyword.
- A task never imports a sibling task. ``joga.tasks._base`` (the shared skill
  scaffold) is not a task: every task may import it, and like ``core`` it
  names no skill.
"""

from __future__ import annotations

import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "joga"
SKILL_WORDS = re.compile(r"strike|dribble|shoot|state_bank", re.IGNORECASE)
SHARED = "joga.tasks._base"
IMPORT = re.compile(r"^\s*(?:from|import)\s+(joga\.[\w.]+)", re.MULTILINE)


def _imports(path: Path) -> list[str]:
    return IMPORT.findall(path.read_text())


def test_core_imports_no_upper_layer():
    for path in (PKG / "core").rglob("*.py"):
        bad = [m for m in _imports(path) if m.startswith(("joga.assets", "joga.tasks"))]
        assert not bad, f"{path.relative_to(PKG)} imports {bad}"


def test_core_names_no_skill():
    for path in [*(PKG / "core").rglob("*.py"), PKG / "tasks" / "_base.py"]:
        hits = sorted(set(SKILL_WORDS.findall(path.read_text())))
        assert not hits, f"{path.relative_to(PKG)} names {hits}"


def test_tasks_do_not_import_siblings():
    for task in (p for p in (PKG / "tasks").iterdir() if p.is_dir()):
        for path in task.rglob("*.py"):
            bad = [m for m in _imports(path)
                   if m.startswith("joga.tasks.") and m != SHARED
                   and not m.startswith(f"joga.tasks.{task.name}")]
            assert not bad, f"{path.relative_to(PKG)} imports {bad}"
