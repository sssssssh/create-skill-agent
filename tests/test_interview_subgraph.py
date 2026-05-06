from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from create_skill_agent.subgraphs.interview import build_interview_subgraph
from create_skill_agent.tools import TOOL_ASK_QUESTION, TOOL_FINALIZE_INTENT


def _ai_tool_call(name: str, args: dict, call_id: str = "tc1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


INTENT = {
    "name": "test-skill",
    "description": "desc",
    "triggers": ["t"],
    "inputs": "in",
    "outputs": "out",
    "edge_cases": [],
    "dependencies": [],
    "needs_scripts": False,
    "needs_references": False,
    "needs_assets": False,
}


def test_interview_one_question_then_finalize(fake_model_factory):
    model = fake_model_factory(
        [
            _ai_tool_call(TOOL_ASK_QUESTION, {"text": "What does it do?"}),
            _ai_tool_call(TOOL_FINALIZE_INTENT, {"intent": INTENT}),
        ]
    )
    graph = build_interview_subgraph(model, checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "t1"}}
    initial = {"interview_messages": [], "interview_complete": False}

    # First invocation reaches wait_answer and interrupts.
    graph.invoke(initial, config=config)

    # Resume with the user's answer; model should then finalize.
    result = graph.invoke(Command(resume="It does X"), config=config)
    assert result["interview_complete"] is True
    assert result["intent"]["name"] == "test-skill"


def test_interview_two_rounds(fake_model_factory):
    model = fake_model_factory(
        [
            _ai_tool_call(TOOL_ASK_QUESTION, {"text": "Q1"}),
            _ai_tool_call(TOOL_ASK_QUESTION, {"text": "Q2"}),
            _ai_tool_call(TOOL_FINALIZE_INTENT, {"intent": INTENT}),
        ]
    )
    graph = build_interview_subgraph(model, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t2"}}

    graph.invoke({"interview_messages": [], "interview_complete": False}, config=config)
    graph.invoke(Command(resume="A1"), config=config)
    result = graph.invoke(Command(resume="A2"), config=config)

    assert result["interview_complete"] is True
    # 2 AI questions + 2 user answers + 1 AI finalize = 5 messages.
    assert len(result["interview_messages"]) == 5
