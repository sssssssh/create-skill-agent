# create-skill-agent

LangGraph (Python) agent that mirrors the core workflow of
[skill-creator](https://github.com/anthropics/skills/tree/main/skills/skill-creator):
multi-turn interview → generate skill files → multi-turn review → persist.
Exposed as a LangGraph Server endpoint.

## Quick start

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # set ANTHROPIC_API_KEY
langgraph dev
```

The server runs at `http://localhost:2024` with assistant id `create_skill`.
See `docs/superpowers/specs/2026-05-06-create-skill-agent-design.md` for the full design,
and `docs/superpowers/plans/2026-05-06-create-skill-agent-v1.md` for the build plan.

## Tests

```bash
pytest                                # unit tests with mock LLM
pytest -m integration                 # real-API smoke tests (requires API key)
ruff check src tests
pyright src tests
```
