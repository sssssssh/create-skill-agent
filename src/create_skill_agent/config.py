"""Agent configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MODEL = "anthropic:claude-sonnet-4-6"
DEFAULT_MAX_REVISIONS = 10


@dataclass(frozen=True)
class AgentConfig:
    model_name: str
    output_dir: str | None
    max_revisions: int
    # Optional overrides for OpenAI-protocol-compatible providers
    # (DeepSeek, Together, vLLM, OpenRouter, etc.). When set, they are
    # forwarded to `init_chat_model` and override the provider SDK's default
    # endpoint. Leaving them unset uses the provider SDK's normal env vars
    # (e.g. OPENAI_API_KEY, ANTHROPIC_API_KEY) and default base URL.
    base_url: str | None
    api_key: str | None


def load_config() -> AgentConfig:
    return AgentConfig(
        model_name=os.environ.get("SKILL_AGENT_MODEL", DEFAULT_MODEL),
        output_dir=os.environ.get("SKILL_AGENT_OUTPUT_DIR") or None,
        max_revisions=int(
            os.environ.get("SKILL_AGENT_MAX_REVISIONS", DEFAULT_MAX_REVISIONS)
        ),
        base_url=os.environ.get("SKILL_AGENT_BASE_URL") or None,
        api_key=os.environ.get("SKILL_AGENT_API_KEY") or None,
    )
