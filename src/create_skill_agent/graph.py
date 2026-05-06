"""Top-level graph wiring: interview -> generate -> review -> persist."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from create_skill_agent.config import load_config
from create_skill_agent.llm import make_model
from create_skill_agent.nodes.generate import make_generate_node
from create_skill_agent.nodes.persist import persist
from create_skill_agent.state import State
from create_skill_agent.subgraphs.interview import build_interview_subgraph
from create_skill_agent.subgraphs.review import build_review_subgraph


def build_graph(
    model: BaseChatModel | None = None,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compile the main graph.

    `model` defaults to the one configured in env. Pass an explicit model in
    tests to inject a FakeChatModel.

    `checkpointer` defaults to `None` so the LangGraph platform's checkpointer
    takes over in production. Tests and local-invocation callers should pass
    an explicit `InMemorySaver()` to enable `interrupt()` / `Command(resume=)`.
    Subgraphs receive `None` and inherit whichever checkpointer the parent
    ends up using.
    """
    if model is None:
        cfg = load_config()
        model = make_model(cfg.model_name, base_url=cfg.base_url, api_key=cfg.api_key)

    interview_sg = build_interview_subgraph(model)
    review_sg = build_review_subgraph(model)
    generate = make_generate_node(model)

    builder = StateGraph(State)
    builder.add_node("interview", interview_sg)
    builder.add_node("generate", generate)
    builder.add_node("review", review_sg)
    builder.add_node("persist", persist)
    builder.add_edge(START, "interview")
    builder.add_edge("interview", "generate")
    builder.add_edge("generate", "review")
    builder.add_edge("review", "persist")
    builder.add_edge("persist", END)
    return builder.compile(checkpointer=checkpointer)


def make_graph():
    """Zero-arg factory for `langgraph.json`.

    The platform's factory classifier only accepts parameters typed as
    `ServerRuntime` / `RunnableConfig`, so we expose a no-arg wrapper here and
    keep `build_graph(model=..., checkpointer=...)` for tests.
    """
    return build_graph()


# `langgraph.json` references this `make_graph` factory by name, so the graph
# (and its underlying model client) is only constructed when the platform
# starts a run. Importing this module at test time does NOT trigger a model
# build, which keeps `pytest` runnable without an API key.
