"""Robot + ball infrastructure shared by every skill.

Layer contract (tests/test_layers.py): ``core`` never imports ``joga.assets``
or ``joga.tasks``, and never names a skill. The ball is shared by every Joga
task, so ball-state terms live here; skill semantics (contact-event
detectors, command schedules, skill-chaining data) live in ``joga.tasks``.
"""
