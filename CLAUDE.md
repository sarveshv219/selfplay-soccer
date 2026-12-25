# joga — index

- PLAN.md: design, milestones (M0–M6, MP), decisions D1–D6. Read before changing structure.
- ASSUMPTIONS.md: every value the paper leaves unspecified, with where it lives in code.
- notes/M<k>.md: per-milestone check results.

Rules:
- Inspect mjlab 1.6.0 source in `.venv` before using an API; never guess.
- Layer contract: `core` never imports `assets`/`tasks` and never names a skill; tasks never
  import siblings (tests/test_layers.py). Agents live only in `core/rl.py`.
- One config per skill: `tasks/<skill>/env_cfg.py`.
- Executables live in `joga.cli` with a `joga-*` console script.
- Cluster (USC CARC) launch scripts live in `workflows/carc/` (see its readme); training is run by the user.
- Checks: `uv run pytest`, `uv run joga-smoke`.
- `joga/__init__.py` imports mjlab first on purpose (discovery re-entry); don't remove it.
