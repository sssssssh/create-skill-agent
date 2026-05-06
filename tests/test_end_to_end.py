"""End-to-end test of the full graph using a scripted FakeChatModel.

The main `build_graph()` does not attach a checkpointer (LangGraph Server
provides one in production). For the E2E test we rebuild the same wiring
with `InMemorySaver` so `interrupt() / Command(resume=)` work locally.
"""

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from create_skill_agent.nodes.generate import make_generate_node
from create_skill_agent.nodes.persist import persist as persist_node
from create_skill_agent.state import State
from create_skill_agent.subgraphs.interview import build_interview_subgraph
from create_skill_agent.subgraphs.review import build_review_subgraph
from create_skill_agent.tools import (
    TOOL_APPROVE,
    TOOL_ASK_QUESTION,
    TOOL_FINALIZE_INTENT,
    TOOL_PRODUCE_FILES,
)


def _tc(name: str, args: dict) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": "x", "type": "tool_call"}],
    )


INTENT = {
    "name": "env-helper",
    "description": "Helps the user manage .env files across projects",
    "triggers": ["set env vars", "create .env file"],
    "inputs": "project path",
    "outputs": ".env file with sensible defaults",
    "edge_cases": ["existing .env file present"],
    "dependencies": [],
    "needs_scripts": False,
    "needs_references": False,
    "needs_assets": False,
}


def _build_test_graph(model):
    b = StateGraph(State)
    b.add_node("interview", build_interview_subgraph(model))
    b.add_node("generate", make_generate_node(model))
    b.add_node("review", build_review_subgraph(model))
    b.add_node("persist", persist_node)
    b.add_edge(START, "interview")
    b.add_edge("interview", "generate")
    b.add_edge("generate", "review")
    b.add_edge("review", "persist")
    b.add_edge("persist", END)
    return b.compile(checkpointer=InMemorySaver())


def test_full_flow_one_question_then_approve(fake_model_factory, tmp_path):
    model = fake_model_factory(
        [
            # interview: ask once, then finalize
            _tc(TOOL_ASK_QUESTION, {"text": "What does it do?"}),
            _tc(TOOL_FINALIZE_INTENT, {"intent": INTENT}),
            # generate
            _tc(
                TOOL_PRODUCE_FILES,
                {
                    "files": [
                        {
                            "path": "SKILL.md",
                            "content": (
                                "---\nname: env-helper\n"
                                "description: Helps with .env files\n---\n# env-helper\n"
                            ),
                        }
                    ]
                },
            ),
            # review classify: approve
            _tc(TOOL_APPROVE, {}),
        ]
    )
    graph = _build_test_graph(model)

    cfg = {"configurable": {"thread_id": "e2e-1"}}
    initial = {
        "interview_messages": [],
        "review_messages": [],
        "interview_complete": False,
        "approved": False,
        "revision_count": 0,
        "max_revisions": 10,
        "output_dir": str(tmp_path),
        "skill_files": {},
        "persisted_paths": [],
    }

    # Run 1: stops at interview interrupt.
    graph.invoke(initial, config=cfg)
    # Resume with answer to interview question.
    graph.invoke(Command(resume="It manages .env files."), config=cfg)
    # After finalize -> generate -> review interrupts; resume with approval.
    final = graph.invoke(Command(resume="lgtm"), config=cfg)

    assert final["approved"] is True
    assert "SKILL.md" in final["skill_files"]
    assert (tmp_path / "env-helper" / "SKILL.md").exists()
    assert final["persist_error"] is None
