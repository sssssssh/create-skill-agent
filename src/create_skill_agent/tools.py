"""Pydantic tool argument schemas for the agent's LLM calls.

These schemas are bound to the model via `model.bind_tools([...])`. Nodes
inspect `AIMessage.tool_calls` directly rather than invoking tools as side
effects, so we expose the schema classes (not @tool callables).

Tool name constants below mirror the class names that LangChain derives by
default (`<ClassName>` for pydantic-class-as-tool). They are used by nodes
to dispatch on which tool the model called.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FileEntry(BaseModel):
    path: str = Field(
        description="Path relative to the skill root, e.g. 'SKILL.md' or 'scripts/run.py'"
    )
    content: str = Field(description="Full file content (no markdown fences, no commentary)")


# --- interview tools ---


class AskQuestionArgs(BaseModel):
    """Ask the user one clarifying question about the skill they want to build."""

    text: str = Field(description="The question to show to the user")


class FinalizeIntentArgs(BaseModel):
    """Mark the interview complete and produce the structured intent."""

    intent: dict = Field(description="Structured SkillIntent matching the State schema")


# --- generate / revise tools ---


class ProduceSkillFilesArgs(BaseModel):
    """Produce the full set of skill files (SKILL.md plus optional sub-resources)."""

    files: list[FileEntry]


# --- review classifier tools ---


class ApproveArgs(BaseModel):
    """User has approved the current draft."""


class RequestRevisionArgs(BaseModel):
    """User wants changes; capture the actionable notes."""

    notes: str = Field(description="Concise summary of what to change")


# Tool name constants (match the pydantic class names used by bind_tools).
TOOL_ASK_QUESTION = "AskQuestionArgs"
TOOL_FINALIZE_INTENT = "FinalizeIntentArgs"
TOOL_PRODUCE_FILES = "ProduceSkillFilesArgs"
TOOL_APPROVE = "ApproveArgs"
TOOL_REQUEST_REVISION = "RequestRevisionArgs"


# bind_tools derives a tool's name from `model_json_schema()["title"]`, which
# defaults to the pydantic class name. These import-time assertions make the
# contract loud: if anyone customizes a schema's title (e.g. via
# `model_config = ConfigDict(title=...)`) the constants above must be updated.
def _assert_tool_name(cls: type[BaseModel], expected: str) -> None:
    actual = cls.model_json_schema().get("title")
    if actual != expected:
        raise AssertionError(
            f"{cls.__name__}.model_json_schema()['title']={actual!r} "
            f"but constant is {expected!r}; update tools.py."
        )


_assert_tool_name(AskQuestionArgs, TOOL_ASK_QUESTION)
_assert_tool_name(FinalizeIntentArgs, TOOL_FINALIZE_INTENT)
_assert_tool_name(ProduceSkillFilesArgs, TOOL_PRODUCE_FILES)
_assert_tool_name(ApproveArgs, TOOL_APPROVE)
_assert_tool_name(RequestRevisionArgs, TOOL_REQUEST_REVISION)
