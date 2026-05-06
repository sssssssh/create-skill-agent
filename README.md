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
cp .env.example .env   # uncomment your provider block, fill in the key
langgraph dev
```

### Model providers

The agent uses LangChain's `init_chat_model` so any provider it supports works.
Set `SKILL_AGENT_MODEL` to a `provider:model` string. For OpenAI-protocol-compatible
providers (DeepSeek, Together, vLLM, OpenRouter, ...), set:

```
SKILL_AGENT_MODEL=openai:<their-model-id>
SKILL_AGENT_BASE_URL=<their-endpoint>
SKILL_AGENT_API_KEY=<their-key>
```

For native Anthropic / OpenAI, set the standard provider env var
(`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`) and leave `SKILL_AGENT_BASE_URL` /
`SKILL_AGENT_API_KEY` unset.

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
