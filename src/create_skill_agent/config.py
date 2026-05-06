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


def load_config() -> AgentConfig:
    return AgentConfig(
        model_name=os.environ.get("SKILL_AGENT_MODEL", DEFAULT_MODEL),
        output_dir=os.environ.get("SKILL_AGENT_OUTPUT_DIR") or None,
        max_revisions=int(
            os.environ.get("SKILL_AGENT_MAX_REVISIONS", DEFAULT_MAX_REVISIONS)
        ),
    )
