"""MJLab task-discovery entry point.

MJLab imports this module through the ``mjlab.tasks`` entry-point group;
``import joga`` intentionally does not. Each skill is a self-registering
package under ``joga.tasks``.

Adding a task: create ``joga.tasks.<name>`` with a ``_TASKS`` table and a
``SKIP_REASON = register_all(_TASKS)``, then import it below.
"""

import joga.tasks.dribble as _dribble
import joga.tasks.match as _match
import joga.tasks.strike as _strike

SKIP_REASON: dict[str, str] = {
    **_dribble.SKIP_REASON,
    **_match.SKIP_REASON,
    **_strike.SKIP_REASON,
}
"""Every task omitted because its optional data (e.g. a DSC state bank) is
unavailable. Empty when everything registered."""
