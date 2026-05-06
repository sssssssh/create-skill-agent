"""Graph state schema for create-skill-agent.

The same `State` is used by the main graph and both subgraphs; LangGraph
merges partial returns from each node automatically (with `add_messages`
acting as the reducer for the two message lists).
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class SkillIntent(TypedDict, total=False):
    name: str
    description: str
    triggers: list[str]
    inputs: str
    outputs: str
    edge_cases: list[str]
    dependencies: list[str]
    needs_scripts: bool
    needs_references: bool
    needs_assets: bool


class State(TypedDict, total=False):
    # Configuration (set on thread start, read-only thereafter).
    model_name: str
    output_dir: str | None
    max_revisions: int

    # Interview phase.
    interview_messages: Annotated[list[BaseMessage], add_messages]
    intent: SkillIntent | None
    interview_complete: bool

    # Generate phase.
    skill_files: dict[str, str]

    # Review phase.
    review_messages: Annotated[list[BaseMessage], add_messages]
    approved: bool
    revision_count: int

    # Persist phase output.
    persisted_paths: list[str]
    persist_error: str | None
