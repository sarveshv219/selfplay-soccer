"""Joga (agile humanoid soccer) on the Unitree G1 in mjlab — sim-only.

MJLab discovers ``joga.registration`` through the ``mjlab.tasks`` entry-point
group (pyproject.toml). That discovery runs inside ``import mjlab``, so mjlab
must be imported **before** any joga submodule that itself imports mjlab:
otherwise discovery re-enters that submodule half-initialized and the task
silently fails to register. Importing mjlab here, first, makes every import
order safe (tests/test_packaging.py). This departs from orcs' lightweight
package root, which exists for downstream consumers that joga does not have.
"""

import mjlab  # noqa: F401 — must precede every joga submodule import (see above)


def __getattr__(name: str):
    if name == "SKIP_REASON":
        from joga.registration import SKIP_REASON

        return SKIP_REASON
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
