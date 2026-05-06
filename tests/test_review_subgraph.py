from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from create_skill_agent.subgraphs.review import build_review_subgraph
from create_skill_agent.tools import (
    TOOL_APPROVE,
    TOOL_PRODUCE_FILES,
    TOOL_REQUEST_REVISION,
)


def _tc(name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": "tc1", "type": "tool_call"}],
    )


def test_first_feedback_approves(fake_model_factory):
    model = fake_model_factory([_tc(TOOL_APPROVE, {})])
    graph = build_review_subgraph(model, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "rev1"}}
    initial = {
        "skill_files": {"SKILL.md": "x"},
        "review_messages": [],
        "revision_count": 0,
        "max_revisions": 10,
        "approved": False,
    }
    graph.invoke(initial, config=config)
    out = graph.invoke(Command(resume="lgtm"), config=config)
    assert out["approved"] is True


def test_one_revision_then_approve(fake_model_factory):
    model = fake_model_factory(
        [
            _tc(TOOL_REQUEST_REVISION, {"notes": "make description punchier"}),
            _tc(TOOL_PRODUCE_FILES, {"files": [{"path": "SKILL.md", "content": "v2"}]}),
            _tc(TOOL_APPROVE, {}),
        ]
    )
    graph = build_review_subgraph(model, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "rev2"}}
    initial = {
        "skill_files": {"SKILL.md": "v1"},
        "review_messages": [],
        "revision_count": 0,
        "max_revisions": 10,
        "approved": False,
        "intent": {"name": "x"},
    }
    graph.invoke(initial, config=config)
    graph.invoke(Command(resume="description is too vague"), config=config)
    out = graph.invoke(Command(resume="lgtm"), config=config)
    assert out["approved"] is True
    assert out["skill_files"]["SKILL.md"] == "v2"
    assert out["revision_count"] == 1


def test_max_revisions_force_exit(fake_model_factory):
    # Always classify as revision; loop must exit on max_revisions hit, not approval.
    model = fake_model_factory(
        [
            _tc(TOOL_REQUEST_REVISION, {"notes": "n"}),
            _tc(TOOL_PRODUCE_FILES, {"files": [{"path": "SKILL.md", "content": "v2"}]}),
            _tc(TOOL_REQUEST_REVISION, {"notes": "n"}),
            _tc(TOOL_PRODUCE_FILES, {"files": [{"path": "SKILL.md", "content": "v3"}]}),
        ]
    )
    graph = build_review_subgraph(model, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "rev3"}}
    initial = {
        "skill_files": {"SKILL.md": "v1"},
        "review_messages": [],
        "revision_count": 0,
        "max_revisions": 2,
        "approved": False,
        "intent": {"name": "x"},
    }
    graph.invoke(initial, config=config)
    graph.invoke(Command(resume="more"), config=config)
    out = graph.invoke(Command(resume="more"), config=config)
    assert out["approved"] is False
    assert out["revision_count"] == 2
