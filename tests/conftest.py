"""Test fixtures: a deterministic FakeToolCallingChatModel for unit tests."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class FakeToolCallingChatModel(BaseChatModel):
    """Replays a pre-scripted sequence of AIMessage responses (with or without tool calls).

    Use this in unit tests to drive nodes/subgraphs deterministically without
    hitting a real model. Each call to `_generate` returns the next scripted
    AIMessage and advances the cursor.
    """

    responses: list[AIMessage] = Field(default_factory=list)
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # noqa: ARG002
        if self.cursor >= len(self.responses):
            raise RuntimeError(
                "FakeToolCallingChatModel exhausted: no more scripted responses"
            )
        msg = self.responses[self.cursor]
        self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: list[Any], **kwargs):  # noqa: ARG002
        # Schemas are only validated by the real model; fake model ignores them
        # because the scripted responses already encode the intended tool calls.
        return self

    def with_retry(self, **kwargs):  # noqa: ARG002
        # Retry wrapping is a no-op for the fake; tests should not exercise retries.
        return self


@pytest.fixture
def fake_model_factory():
    def _make(responses: list[AIMessage]) -> FakeToolCallingChatModel:
        return FakeToolCallingChatModel(responses=responses)

    return _make
