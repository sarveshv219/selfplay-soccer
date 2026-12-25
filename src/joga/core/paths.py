"""Filesystem roots — the single source of path truth. No caller does
``__file__`` depth math, so moving a module never orphans a file.

Resolution order: env override -> checkout discovery -> per-user fallback.

  JOGA_ROOT        owning root   (default: the checkout, else $XDG_DATA_HOME/joga)
  JOGA_DATA_ROOT   generated data, e.g. DSC state banks (default: <root>/data)

These are import-time constants and never assert existence: absent data must
degrade to a skipped task registration, not a broken ``import joga``.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["REPO_ROOT", "DATA_ROOT", "NOTES_ROOT"]

_MARKERS = ("pyproject.toml", "uv.lock")
"""Files that mark the checkout root — both must be present."""


def _env(var: str) -> Path | None:
    val = os.environ.get(var)
    return Path(val).expanduser().resolve() if val else None


def _checkout_root() -> Path | None:
    here = Path(__file__).resolve()
    for d in here.parents:
        if all((d / m).exists() for m in _MARKERS):
            return d
    return None


def _installed_root() -> Path:
    """Stable, user-writable owner for a non-editable installation."""
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local/share"
    return (base / "joga").resolve()


REPO_ROOT: Path = _env("JOGA_ROOT") or _checkout_root() or _installed_root()
DATA_ROOT: Path = _env("JOGA_DATA_ROOT") or REPO_ROOT / "data"
NOTES_ROOT: Path = REPO_ROOT / "notes"
