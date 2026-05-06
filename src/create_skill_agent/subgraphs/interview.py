"""Interview subgraph: multi-turn Q&A loop driven by `interrupt()`.

Flow:
    SUB_START -> ask_or_finalize --[finalize]--> SUB_END
                       |
                       +--[ask]--> wait_answer (interrupt) --+
                                                              |
                       +<-----------------------------------+
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from create_skill_agent.llm import load_prompt
from create_skill_agent.state import State
from create_skill_agent.tools import (
    AskQuestionArgs,
    FinalizeIntentArgs,
    TOOL_ASK_QUESTION,
    TOOL_FINALIZE_INTENT,
)


def build_interview_subgraph(
    model: BaseChatModel,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Build the interview subgraph.

    `checkpointer` is `None` by default so that, when this subgraph is added as
    a node in a parent graph, it inherits the parent's checkpointer (the
    LangGraph platform's persistence). Tests that invoke the subgraph in
    isolation should pass an explicit `InMemorySaver()` to enable interrupts.
    """
    bound = model.bind_tools([AskQuestionArgs, FinalizeIntentArgs])
    system = SystemMessage(content=load_prompt("interview_system"))

    def ask_or_finalize(state: State) -> dict:
        history = state.get("interview_messages", []) or []
        messages = [system, *history]
        response: AIMessage = bound.invoke(messages)  # type: ignore[assignment]

        if not response.tool_calls:
            # Single retry with an explicit nudge before failing the node.
            nudge = HumanMessage(
                content=(
                    "Please call exactly one of the available tools "
                    f"({TOOL_ASK_QUESTION} or {TOOL_FINALIZE_INTENT})."
                )
            )
            response = bound.invoke([*messages, nudge])  # type: ignore[assignment]
            if not response.tool_calls:
                raise RuntimeError(
                    "Interview model did not produce a tool call after one retry"
                )

        call = response.tool_calls[0]
        if call["name"] == TOOL_FINALIZE_INTENT:
            return {
                "interview_messages": [response],
                "intent": call["args"].get("intent"),
                "interview_complete": True,
            }
        return {"interview_messages": [response]}

    def wait_answer(state: State) -> dict:
        history = state.get("interview_messages", []) or []
        last = history[-1] if history else None
        question_text = ""
        if isinstance(last, AIMessage) and last.tool_calls:
            question_text = last.tool_calls[0]["args"].get("text", "")

        answer = interrupt({"type": "question", "content": question_text})
        # Empty resume → re-interrupt with the same payload (no extra LLM call).
        while not isinstance(answer, str) or not answer.strip():
            answer = interrupt({"type": "question", "content": question_text})
        return {"interview_messages": [HumanMessage(content=str(answer))]}

    def route(state: State) -> str:
        return END if state.get("interview_complete") else "wait_answer"

    builder = StateGraph(State)
    builder.add_node("ask_or_finalize", ask_or_finalize)
    builder.add_node("wait_answer", wait_answer)
    builder.add_edge(START, "ask_or_finalize")
    builder.add_conditional_edges(
        "ask_or_finalize",
        route,
        {END: END, "wait_answer": "wait_answer"},
    )
    builder.add_edge("wait_answer", "ask_or_finalize")
    return builder.compile(checkpointer=checkpointer)
