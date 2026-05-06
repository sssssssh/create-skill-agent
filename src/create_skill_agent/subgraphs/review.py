"""Review subgraph: present current draft, classify feedback, revise if needed.

Flow:
    SUB_START -> present_and_wait (interrupt) -> classify_feedback --[approved]--> SUB_END
                                                          |
                                                       [revise]
                                                          v
                                                       revise --> present_and_wait
"""

from __future__ import annotations

import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from create_skill_agent.llm import load_prompt
from create_skill_agent.state import State
from create_skill_agent.tools import (
    ApproveArgs,
    ProduceSkillFilesArgs,
    RequestRevisionArgs,
    TOOL_APPROVE,
    TOOL_PRODUCE_FILES,
    TOOL_REQUEST_REVISION,
)


def build_review_subgraph(
    model: BaseChatModel,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Build the review subgraph.

    See `build_interview_subgraph` for the rationale on the optional
    `checkpointer` kwarg (default `None` to inherit from a parent graph).
    """
    classifier = model.bind_tools([ApproveArgs, RequestRevisionArgs])
    reviser = model.bind_tools([ProduceSkillFilesArgs])
    classify_system = SystemMessage(content=load_prompt("classify_system"))
    revise_system = SystemMessage(content=load_prompt("revise_system"))

    def present_and_wait(state: State) -> dict:
        payload = {
            "type": "review",
            "files": state.get("skill_files", {}),
            "revision_count": state.get("revision_count", 0),
        }
        feedback = interrupt(payload)
        while not isinstance(feedback, str) or not feedback.strip():
            feedback = interrupt(payload)
        return {"review_messages": [HumanMessage(content=str(feedback))]}

    def classify_feedback(state: State) -> dict:
        review_messages = state.get("review_messages", []) or []
        if not review_messages:
            # Should be unreachable: present_and_wait always appends a HumanMessage
            # before this node runs; defensively treat as a non-approval.
            return {"approved": False}
        last_user = review_messages[-1]
        response: AIMessage = classifier.invoke(  # type: ignore[assignment]
            [classify_system, last_user]
        )
        if not response.tool_calls:
            # Treat unparsable as a revision request rather than failing the loop.
            return {"approved": False, "review_messages": [response]}

        name = response.tool_calls[0]["name"]
        if name == TOOL_APPROVE:
            return {"approved": True, "review_messages": [response]}
        return {"approved": False, "review_messages": [response]}

    def revise(state: State) -> dict:
        revision_notes = ""
        for m in reversed(state.get("review_messages", []) or []):
            tool_calls = getattr(m, "tool_calls", None) or []
            if (
                isinstance(m, AIMessage)
                and tool_calls
                and tool_calls[0]["name"] == TOOL_REQUEST_REVISION
            ):
                revision_notes = tool_calls[0]["args"].get("notes", "")
                break

        prompt_input = HumanMessage(
            content=(
                "Revision notes:\n"
                f"{revision_notes}\n\n"
                "Current files:\n"
                f"{json.dumps(state.get('skill_files', {}), indent=2, ensure_ascii=False)}\n\n"
                "Original intent:\n"
                f"{json.dumps(state.get('intent') or {}, indent=2, ensure_ascii=False)}"
            )
        )
        response: AIMessage = reviser.invoke(  # type: ignore[assignment]
            [revise_system, prompt_input]
        )
        call = next(
            (tc for tc in response.tool_calls or [] if tc["name"] == TOOL_PRODUCE_FILES),
            None,
        )
        if call is None:
            raise RuntimeError(
                "Reviser did not produce a ProduceSkillFiles tool call"
            )
        files = {f["path"]: f["content"] for f in call["args"]["files"]}
        return {
            "skill_files": files,
            "revision_count": state.get("revision_count", 0) + 1,
        }

    def route_after_classify(state: State) -> str:
        if state.get("approved"):
            return END
        if state.get("revision_count", 0) >= state.get("max_revisions", 10):
            return END
        return "revise"

    builder = StateGraph(State)
    builder.add_node("present_and_wait", present_and_wait)
    builder.add_node("classify_feedback", classify_feedback)
    builder.add_node("revise", revise)
    builder.add_edge(START, "present_and_wait")
    builder.add_edge("present_and_wait", "classify_feedback")
    builder.add_conditional_edges(
        "classify_feedback",
        route_after_classify,
        {END: END, "revise": "revise"},
    )
    builder.add_edge("revise", "present_and_wait")
    return builder.compile(checkpointer=checkpointer)
