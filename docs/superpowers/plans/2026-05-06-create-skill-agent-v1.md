# create-skill-agent v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a LangGraph (Python) agent that mirrors skill-creator's core workflow (interview → generate → multi-turn review → persist), exposed via LangGraph Server.

**Architecture:** Phase pipeline `interview_sg → generate → review_sg → persist`. Interview and review are subgraphs that loop with `interrupt() / Command(resume=)` for human-in-the-loop; generate and persist are single nodes. Tool-calling for branch decisions; full-file replacement for revisions.

**Tech Stack:** LangGraph 0.2+, LangChain 0.3+, langchain-anthropic, pydantic v2, pytest, ruff, pyright.

**Spec:** `docs/superpowers/specs/2026-05-06-create-skill-agent-design.md`

---

## File Structure

```
create-skill-agent/
├── pyproject.toml
├── langgraph.json
├── .env.example
├── .gitignore
├── README.md
├── src/create_skill_agent/
│   ├── __init__.py
│   ├── state.py
│   ├── config.py
│   ├── tools.py
│   ├── llm.py
│   ├── graph.py
│   ├── subgraphs/
│   │   ├── __init__.py
│   │   ├── interview.py
│   │   └── review.py
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── generate.py
│   │   └── persist.py
│   └── prompts/
│       ├── interview_system.md
│       ├── generate_system.md
│       ├── classify_system.md
│       └── revise_system.md
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_config.py
    ├── test_llm.py
    ├── test_tools.py
    ├── test_interview_subgraph.py
    ├── test_generate_node.py
    ├── test_review_subgraph.py
    ├── test_persist_node.py
    ├── test_graph.py
    └── test_end_to_end.py
```

---

## Task 1: Project scaffolding

**Files:** `pyproject.toml`, `.env.example`, `.gitignore`, `README.md`, `langgraph.json`, `src/create_skill_agent/__init__.py`, `tests/__init__.py`, `tests/conftest.py`

- [ ] **Step 1.1: Write `pyproject.toml`**

```toml
[project]
name = "create-skill-agent"
version = "0.1.0"
description = "LangGraph agent that creates Claude skills (mirrors skill-creator workflow)"
requires-python = ">=3.11"
dependencies = [
  "langgraph>=0.2.50",
  "langchain>=0.3.0",
  "langchain-anthropic>=0.3.0",
  "langchain-openai>=0.3.0",
  "pydantic>=2.7",
  "python-dotenv>=1.0",
]

[project.optional-dependencies]
dev = [
  "pytest>=8",
  "pytest-asyncio>=0.23",
  "pyright>=1.1.380",
  "ruff>=0.6",
  "langgraph-cli[inmem]>=0.1.55",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/create_skill_agent"]

[tool.hatch.build.targets.wheel.force-include]
"src/create_skill_agent/prompts" = "create_skill_agent/prompts"

[tool.pytest.ini_options]
asyncio_mode = "auto"
markers = ["integration: real-API integration test (requires ANTHROPIC_API_KEY)"]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.pyright]
include = ["src", "tests"]
strict = ["src/create_skill_agent"]
```

- [ ] **Step 1.2: Write `.env.example`**

```bash
ANTHROPIC_API_KEY=
SKILL_AGENT_MODEL=anthropic:claude-sonnet-4-6
SKILL_AGENT_OUTPUT_DIR=
SKILL_AGENT_MAX_REVISIONS=10
```

- [ ] **Step 1.3: Write `.gitignore`**

```
__pycache__/
*.pyc
.venv/
.env
.pytest_cache/
.ruff_cache/
.langgraph_api/
dist/
*.egg-info/
out/
```

- [ ] **Step 1.4: Write `langgraph.json`**

```json
{
  "dependencies": ["."],
  "graphs": {
    "create_skill": "./src/create_skill_agent/graph.py:graph"
  },
  "env": ".env"
}
```

- [ ] **Step 1.5: Write `README.md`**

Brief: project name, what it does, link to design doc, quick-start (`uv sync && langgraph dev`).

- [ ] **Step 1.6: Create empty `__init__.py` files**

- `src/create_skill_agent/__init__.py` (just `__version__ = "0.1.0"`)
- `tests/__init__.py` (empty)

- [ ] **Step 1.7: Write `tests/conftest.py`**

```python
"""Test fixtures: a deterministic FakeToolCallingChatModel for unit tests."""
from __future__ import annotations
from typing import Any
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import Field
import pytest


class FakeToolCallingChatModel(BaseChatModel):
    """Replays a pre-scripted sequence of tool calls / text responses."""

    responses: list[AIMessage] = Field(default_factory=list)
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.cursor >= len(self.responses):
            raise RuntimeError("FakeToolCallingChatModel exhausted: no more scripted responses")
        msg = self.responses[self.cursor]
        self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: list[BaseTool] | list[Any], **kwargs):
        # Tools are referenced for schema-validation but ignored at runtime;
        # scripted responses already encode the intended tool calls.
        return self


@pytest.fixture
def fake_model_factory():
    def _make(responses: list[AIMessage]) -> FakeToolCallingChatModel:
        return FakeToolCallingChatModel(responses=responses)
    return _make
```

- [ ] **Step 1.8: Run `pyright --version` and `pytest --version` to verify environments**

If venv not set up: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`.

- [ ] **Step 1.9: Commit**

```bash
git add pyproject.toml .env.example .gitignore README.md langgraph.json src tests
git commit -m "chore: scaffold create-skill-agent package"
```

---

## Task 2: State schema

**Files:** Create `src/create_skill_agent/state.py`

- [ ] **Step 2.1: Write `state.py`**

```python
"""Graph state schema for create-skill-agent."""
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
    # Configuration (set on thread start, read-only thereafter)
    model_name: str
    output_dir: str | None
    max_revisions: int

    # Interview phase
    interview_messages: Annotated[list[BaseMessage], add_messages]
    intent: SkillIntent | None
    interview_complete: bool

    # Generate phase
    skill_files: dict[str, str]

    # Review phase
    review_messages: Annotated[list[BaseMessage], add_messages]
    approved: bool
    revision_count: int

    # Persist phase output
    persisted_paths: list[str]
    persist_error: str | None
```

- [ ] **Step 2.2: Verify import works**

```bash
python -c "from create_skill_agent.state import State, SkillIntent; print('ok')"
```
Expected: `ok`.

- [ ] **Step 2.3: Commit**

```bash
git add src/create_skill_agent/state.py
git commit -m "feat: add state schema (State, SkillIntent)"
```

---

## Task 3: Config loader

**Files:** Create `src/create_skill_agent/config.py`, `tests/test_config.py`

- [ ] **Step 3.1: Write failing test `tests/test_config.py`**

```python
import os
from create_skill_agent.config import AgentConfig, load_config


def test_load_config_defaults(monkeypatch):
    monkeypatch.delenv("SKILL_AGENT_MODEL", raising=False)
    monkeypatch.delenv("SKILL_AGENT_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("SKILL_AGENT_MAX_REVISIONS", raising=False)
    cfg = load_config()
    assert cfg.model_name == "anthropic:claude-sonnet-4-6"
    assert cfg.output_dir is None
    assert cfg.max_revisions == 10


def test_load_config_from_env(monkeypatch):
    monkeypatch.setenv("SKILL_AGENT_MODEL", "openai:gpt-4o")
    monkeypatch.setenv("SKILL_AGENT_OUTPUT_DIR", "/tmp/skills")
    monkeypatch.setenv("SKILL_AGENT_MAX_REVISIONS", "5")
    cfg = load_config()
    assert cfg.model_name == "openai:gpt-4o"
    assert cfg.output_dir == "/tmp/skills"
    assert cfg.max_revisions == 5
```

- [ ] **Step 3.2: Run test, expect failure (module missing)**

```bash
pytest tests/test_config.py -v
```

- [ ] **Step 3.3: Implement `config.py`**

```python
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
        max_revisions=int(os.environ.get("SKILL_AGENT_MAX_REVISIONS", DEFAULT_MAX_REVISIONS)),
    )
```

- [ ] **Step 3.4: Run tests, expect pass**

```bash
pytest tests/test_config.py -v
```

- [ ] **Step 3.5: Commit**

```bash
git add src/create_skill_agent/config.py tests/test_config.py
git commit -m "feat: add config loader from environment variables"
```

---

## Task 4: Tool schemas

**Files:** Create `src/create_skill_agent/tools.py`, `tests/test_tools.py`

- [ ] **Step 4.1: Write failing test `tests/test_tools.py`**

```python
from create_skill_agent.tools import (
    AskQuestionArgs,
    FinalizeIntentArgs,
    ProduceSkillFilesArgs,
    ApproveArgs,
    RequestRevisionArgs,
    FileEntry,
)


def test_file_entry_roundtrip():
    fe = FileEntry(path="SKILL.md", content="hello")
    assert fe.path == "SKILL.md"
    assert fe.content == "hello"


def test_finalize_intent_args():
    args = FinalizeIntentArgs(intent={
        "name": "test-skill",
        "description": "desc",
        "triggers": ["t1"],
        "inputs": "in",
        "outputs": "out",
        "edge_cases": [],
        "dependencies": [],
        "needs_scripts": False,
        "needs_references": False,
        "needs_assets": False,
    })
    assert args.intent["name"] == "test-skill"


def test_produce_skill_files_args():
    args = ProduceSkillFilesArgs(files=[FileEntry(path="SKILL.md", content="x")])
    assert len(args.files) == 1
    assert args.files[0].path == "SKILL.md"


def test_ask_question_and_approve_and_revise():
    assert AskQuestionArgs(text="What is X?").text == "What is X?"
    assert ApproveArgs().model_dump() == {}
    assert RequestRevisionArgs(notes="too vague").notes == "too vague"
```

- [ ] **Step 4.2: Run test, expect failure**

```bash
pytest tests/test_tools.py -v
```

- [ ] **Step 4.3: Implement `tools.py`**

```python
"""Pydantic tool argument schemas for the agent's LLM calls.

Tools are bound to the model via `model.bind_tools([...])`.
We expose the schemas (not @tool callables) because nodes parse `tool_calls`
directly off the AIMessage rather than invoking tools as side effects.
"""
from __future__ import annotations
from pydantic import BaseModel, Field


class FileEntry(BaseModel):
    path: str = Field(description="Path relative to skill root, e.g. 'SKILL.md' or 'scripts/run.py'")
    content: str = Field(description="Full file content (no markdown fences)")


# --- interview tools ---

class AskQuestionArgs(BaseModel):
    """Ask the user one clarifying question about the skill they want to build."""
    text: str = Field(description="The question to show to the user")


class FinalizeIntentArgs(BaseModel):
    """Mark interview complete and produce the structured intent."""
    intent: dict = Field(description="Structured SkillIntent matching the State schema")


# --- generate / revise tools ---

class ProduceSkillFilesArgs(BaseModel):
    """Produce the full set of skill files (SKILL.md, scripts/, references/, assets/)."""
    files: list[FileEntry]


# --- review classifier tools ---

class ApproveArgs(BaseModel):
    """User has approved the current draft."""
    pass


class RequestRevisionArgs(BaseModel):
    """User wants changes; capture the actionable notes."""
    notes: str = Field(description="Concise summary of what to change")


# Convenience tool name constants used to inspect AIMessage.tool_calls
TOOL_ASK_QUESTION = "AskQuestionArgs"
TOOL_FINALIZE_INTENT = "FinalizeIntentArgs"
TOOL_PRODUCE_FILES = "ProduceSkillFilesArgs"
TOOL_APPROVE = "ApproveArgs"
TOOL_REQUEST_REVISION = "RequestRevisionArgs"
```

- [ ] **Step 4.4: Run tests**

```bash
pytest tests/test_tools.py -v
```

- [ ] **Step 4.5: Commit**

```bash
git add src/create_skill_agent/tools.py tests/test_tools.py
git commit -m "feat: define pydantic tool schemas"
```

---

## Task 5: LLM helpers + prompt loader

**Files:** Create `src/create_skill_agent/llm.py`, `tests/test_llm.py`

- [ ] **Step 5.1: Write failing test `tests/test_llm.py`**

```python
from create_skill_agent.llm import load_prompt


def test_load_prompt_reads_packaged_file(tmp_path, monkeypatch):
    # The four real prompt files will be created in Task 6.
    # For now just assert load_prompt raises informatively for missing.
    import pytest
    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent_prompt")
```

- [ ] **Step 5.2: Implement `llm.py`**

```python
"""Model factory and prompt loader."""
from __future__ import annotations
from functools import lru_cache
from importlib.resources import files
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


def make_model(model_name: str) -> BaseChatModel:
    """Wrap init_chat_model with our defaults (e.g. retry policy)."""
    model = init_chat_model(model_name)
    # 3 retries on transient errors; LangChain handles exponential backoff.
    return model.with_retry(stop_after_attempt=3)


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Load a prompt file from the packaged prompts/ directory.

    `name` is the file stem, e.g. 'interview_system' loads 'interview_system.md'.
    """
    resource = files("create_skill_agent.prompts").joinpath(f"{name}.md")
    if not resource.is_file():
        raise FileNotFoundError(f"prompt not found: {name}.md")
    return resource.read_text(encoding="utf-8")
```

- [ ] **Step 5.3: Run test, expect pass (FileNotFoundError raised)**

```bash
pytest tests/test_llm.py -v
```

- [ ] **Step 5.4: Commit**

```bash
git add src/create_skill_agent/llm.py tests/test_llm.py
git commit -m "feat: add model factory and prompt loader"
```

---

## Task 6: Prompt files

**Files:** Create four files under `src/create_skill_agent/prompts/`

- [ ] **Step 6.1: Write `interview_system.md`**

```markdown
You are interviewing a user to understand a Claude skill they want to create.

A Claude skill is a directory containing:
- `SKILL.md` with YAML frontmatter (`name`, `description`) and Markdown instructions
- Optional `scripts/`, `references/`, `assets/` subdirectories

Your job is to ask **one focused question at a time** until you have enough information
to produce a complete, well-scoped skill. Cover (in roughly this order):

1. **Name and one-line description** of the skill
2. **Triggers**: what user requests/contexts should activate this skill?
3. **Inputs**: what does the user provide?
4. **Outputs**: what should the skill produce?
5. **Edge cases / constraints**: failure modes, things to avoid, ambiguity to handle
6. **Dependencies**: tools, libraries, external services, schemas the skill relies on
7. **Sub-resources**: does the skill need scripts (executable code), references
   (documentation/specs), or assets (templates/icons/fonts)?

Rules:
- Ask ONE question per turn. Prefer multiple-choice phrasings when possible.
- Do NOT assume. If something is ambiguous, ask.
- When the user's earlier answers cover the next topic, skip it.
- Stop and call `FinalizeIntentArgs` once you can fill all SkillIntent fields with
  confidence. Be willing to finalize after 5-10 turns; do not over-interview.

Always call exactly one tool: `AskQuestionArgs` to ask, or `FinalizeIntentArgs` to finish.
```

- [ ] **Step 6.2: Write `generate_system.md`**

```markdown
You are producing a complete Claude skill based on the user's structured intent
and interview transcript.

Output via the `ProduceSkillFilesArgs` tool. Always include `SKILL.md`. Include
files under `scripts/`, `references/`, `assets/` only when the intent flags them
as needed.

`SKILL.md` requirements:
- YAML frontmatter at the top with exactly `name:` and `description:` keys
- `name` must match `intent.name` (kebab-case)
- `description` must clearly state WHEN the skill should trigger (be "pushy" — Claude
  tends to under-invoke skills if descriptions are too narrow)
- Body is Markdown: a brief overview, then concrete instructions / workflow
- Keep total length under ~500 lines; move detail to references/ if longer

`scripts/<name>.py` files:
- Real executable Python (or shell), not pseudocode
- Top-of-file docstring explains usage

`references/<name>.md` files:
- Long-form documentation, schemas, or examples too detailed for SKILL.md

`assets/` files:
- Static assets (templates, fonts, icons). Use plausible filenames; if you cannot
  produce the binary content, omit the file rather than fabricate.

Do NOT wrap content in markdown code fences. Each `FileEntry.content` is the raw
file body. Do NOT include narration or commentary outside tool calls.
```

- [ ] **Step 6.3: Write `classify_system.md`**

```markdown
Classify the user's review feedback as either approval or a revision request.

Call exactly one tool:
- `ApproveArgs` if the user clearly accepts the current draft (e.g. "lgtm",
  "ship it", "looks good", "approved", "yes go ahead")
- `RequestRevisionArgs` with concise `notes` summarizing what they want changed,
  for anything else (including ambiguous responses — when in doubt, treat as
  revision request)

The user's last message is the only input you should consider.
```

- [ ] **Step 6.4: Write `revise_system.md`**

```markdown
You are revising the current skill files based on user feedback.

You are given:
- The user's revision notes
- The original structured intent
- The current `skill_files` map

Apply the requested changes minimally. Do NOT refactor unrelated content. Output
the FULL updated file map via `ProduceSkillFilesArgs` (re-emit unchanged files
verbatim).

Same content rules as the generate prompt: no markdown fences, no narration
outside tool calls.
```

- [ ] **Step 6.5: Update test in `tests/test_llm.py`**

Add a test that loads each real prompt:

```python
import pytest
from create_skill_agent.llm import load_prompt


@pytest.mark.parametrize("name", [
    "interview_system",
    "generate_system",
    "classify_system",
    "revise_system",
])
def test_load_real_prompts(name):
    text = load_prompt(name)
    assert len(text) > 50, f"{name} prompt looks too short"
```

- [ ] **Step 6.6: Run tests**

```bash
pytest tests/test_llm.py -v
```

- [ ] **Step 6.7: Commit**

```bash
git add src/create_skill_agent/prompts tests/test_llm.py
git commit -m "feat: add four system prompts (interview/generate/classify/revise)"
```

---

## Task 7: interview subgraph

**Files:** Create `src/create_skill_agent/subgraphs/__init__.py`, `src/create_skill_agent/subgraphs/interview.py`, `tests/test_interview_subgraph.py`

- [ ] **Step 7.1: Write failing test**

```python
# tests/test_interview_subgraph.py
from langchain_core.messages import AIMessage
from langgraph.types import Command
from create_skill_agent.state import State
from create_skill_agent.subgraphs.interview import build_interview_subgraph
from create_skill_agent.tools import TOOL_ASK_QUESTION, TOOL_FINALIZE_INTENT


def _ai_tool_call(name: str, args: dict, call_id: str = "tc1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def test_interview_one_question_then_finalize(fake_model_factory):
    intent = {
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
    model = fake_model_factory([
        _ai_tool_call(TOOL_ASK_QUESTION, {"text": "What does it do?"}),
        _ai_tool_call(TOOL_FINALIZE_INTENT, {"intent": intent}),
    ])
    graph = build_interview_subgraph(model)

    config = {"configurable": {"thread_id": "t1"}}
    initial: State = {"interview_messages": [], "interview_complete": False}

    # First invocation interrupts after asking the question.
    result = graph.invoke(initial, config=config)
    assert "__interrupt__" in result or result.get("interview_complete") is False

    # Resume with the user's answer.
    result = graph.invoke(Command(resume="It does X"), config=config)
    assert result["interview_complete"] is True
    assert result["intent"]["name"] == "test-skill"
```

- [ ] **Step 7.2: Run test, expect failure (module missing)**

```bash
pytest tests/test_interview_subgraph.py -v
```

- [ ] **Step 7.3: Implement subgraph**

`src/create_skill_agent/subgraphs/__init__.py`: empty.

`src/create_skill_agent/subgraphs/interview.py`:

```python
"""Interview subgraph: multi-turn Q&A loop with interrupt for human input."""
from __future__ import annotations
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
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


def build_interview_subgraph(model: BaseChatModel):
    bound = model.bind_tools([AskQuestionArgs, FinalizeIntentArgs])
    system = SystemMessage(content=load_prompt("interview_system"))

    def ask_or_finalize(state: State) -> dict:
        messages = [system, *state.get("interview_messages", [])]
        response: AIMessage = bound.invoke(messages)  # type: ignore[assignment]

        if not response.tool_calls:
            # Model didn't follow protocol; one retry with explicit nudge.
            nudge = HumanMessage(
                content="Please call exactly one of the available tools "
                f"({TOOL_ASK_QUESTION} or {TOOL_FINALIZE_INTENT})."
            )
            response = bound.invoke([*messages, nudge])  # type: ignore[assignment]
            if not response.tool_calls:
                raise RuntimeError("Interview model did not produce a tool call after retry")

        call = response.tool_calls[0]
        if call["name"] == TOOL_FINALIZE_INTENT:
            return {
                "interview_messages": [response],
                "intent": call["args"]["intent"],
                "interview_complete": True,
            }
        # Otherwise it's an ask_question.
        return {"interview_messages": [response]}

    def wait_answer(state: State) -> dict:
        last = state["interview_messages"][-1]
        question_text = ""
        if isinstance(last, AIMessage) and last.tool_calls:
            question_text = last.tool_calls[0]["args"].get("text", "")
        answer = interrupt({"type": "question", "content": question_text})
        if not isinstance(answer, str) or not answer.strip():
            # Empty resume → re-interrupt with same payload (no LLM call).
            answer = interrupt({"type": "question", "content": question_text})
        return {"interview_messages": [HumanMessage(content=str(answer))]}

    def route(state: State) -> str:
        return END if state.get("interview_complete") else "wait_answer"

    builder = StateGraph(State)
    builder.add_node("ask_or_finalize", ask_or_finalize)
    builder.add_node("wait_answer", wait_answer)
    builder.add_edge(START, "ask_or_finalize")
    builder.add_conditional_edges("ask_or_finalize", route, {END: END, "wait_answer": "wait_answer"})
    builder.add_edge("wait_answer", "ask_or_finalize")
    return builder.compile(checkpointer=InMemorySaver())
```

- [ ] **Step 7.4: Run tests, expect pass**

```bash
pytest tests/test_interview_subgraph.py -v
```

- [ ] **Step 7.5: Commit**

```bash
git add src/create_skill_agent/subgraphs tests/test_interview_subgraph.py
git commit -m "feat: add interview subgraph with interrupt-driven Q&A loop"
```

---

## Task 8: generate node

**Files:** Create `src/create_skill_agent/nodes/__init__.py`, `src/create_skill_agent/nodes/generate.py`, `tests/test_generate_node.py`

- [ ] **Step 8.1: Write failing test**

```python
# tests/test_generate_node.py
from langchain_core.messages import AIMessage
from create_skill_agent.nodes.generate import make_generate_node
from create_skill_agent.tools import TOOL_PRODUCE_FILES


def _files_call(files: list[dict]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{
            "name": TOOL_PRODUCE_FILES,
            "args": {"files": files},
            "id": "tc1",
            "type": "tool_call",
        }],
    )


def test_generate_writes_skill_files(fake_model_factory):
    model = fake_model_factory([
        _files_call([
            {"path": "SKILL.md", "content": "---\nname: x\ndescription: y\n---\n"},
            {"path": "scripts/run.py", "content": "print('hi')\n"},
        ])
    ])
    node = make_generate_node(model)
    state = {
        "intent": {
            "name": "x", "description": "y", "triggers": [], "inputs": "",
            "outputs": "", "edge_cases": [], "dependencies": [],
            "needs_scripts": True, "needs_references": False, "needs_assets": False,
        },
        "interview_messages": [],
    }
    out = node(state)
    assert "SKILL.md" in out["skill_files"]
    assert out["skill_files"]["scripts/run.py"] == "print('hi')\n"
    assert out["revision_count"] == 0
```

- [ ] **Step 8.2: Run test, expect failure**

```bash
pytest tests/test_generate_node.py -v
```

- [ ] **Step 8.3: Implement**

`src/create_skill_agent/nodes/__init__.py`: empty.

`src/create_skill_agent/nodes/generate.py`:

```python
"""Generate node: produce the full skill file map in one LLM call."""
from __future__ import annotations
import json
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from create_skill_agent.llm import load_prompt
from create_skill_agent.state import State
from create_skill_agent.tools import ProduceSkillFilesArgs, TOOL_PRODUCE_FILES


def _format_input(state: State) -> str:
    intent = state.get("intent") or {}
    transcript_lines = []
    for m in state.get("interview_messages", []):
        role = m.__class__.__name__.replace("Message", "").lower()
        text = getattr(m, "content", "") or ""
        if not text and getattr(m, "tool_calls", None):
            text = m.tool_calls[0]["args"].get("text", "") or json.dumps(m.tool_calls[0]["args"])
        transcript_lines.append(f"{role}: {text}")
    return (
        "Structured intent:\n"
        f"{json.dumps(intent, indent=2, ensure_ascii=False)}\n\n"
        "Interview transcript (for additional context):\n"
        + "\n".join(transcript_lines)
    )


def make_generate_node(model: BaseChatModel):
    bound = model.bind_tools([ProduceSkillFilesArgs])
    system = SystemMessage(content=load_prompt("generate_system"))

    def generate(state: State) -> dict:
        messages = [system, HumanMessage(content=_format_input(state))]
        response: AIMessage = bound.invoke(messages)  # type: ignore[assignment]

        call = _extract_files_call(response)
        if call is None:
            nudge = HumanMessage(content=f"Please call exactly the {TOOL_PRODUCE_FILES} tool.")
            response = bound.invoke([*messages, nudge])  # type: ignore[assignment]
            call = _extract_files_call(response)
            if call is None:
                raise RuntimeError("Generate model did not produce a ProduceSkillFiles tool call")

        files = {f["path"]: f["content"] for f in call["args"]["files"]}
        if "SKILL.md" not in files:
            raise RuntimeError("Generated file map missing required SKILL.md")
        return {"skill_files": files, "revision_count": 0}

    return generate


def _extract_files_call(msg: AIMessage) -> dict | None:
    for tc in msg.tool_calls or []:
        if tc["name"] == TOOL_PRODUCE_FILES:
            return tc
    return None
```

- [ ] **Step 8.4: Run tests**

```bash
pytest tests/test_generate_node.py -v
```

- [ ] **Step 8.5: Commit**

```bash
git add src/create_skill_agent/nodes/__init__.py src/create_skill_agent/nodes/generate.py tests/test_generate_node.py
git commit -m "feat: add generate node producing full skill file map"
```

---

## Task 9: review subgraph

**Files:** Create `src/create_skill_agent/subgraphs/review.py`, `tests/test_review_subgraph.py`

- [ ] **Step 9.1: Write failing tests**

```python
# tests/test_review_subgraph.py
from langchain_core.messages import AIMessage
from langgraph.types import Command
from create_skill_agent.subgraphs.review import build_review_subgraph
from create_skill_agent.tools import (
    TOOL_APPROVE,
    TOOL_REQUEST_REVISION,
    TOOL_PRODUCE_FILES,
)


def _tc(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "tc1", "type": "tool_call"}])


def test_first_feedback_approves(fake_model_factory):
    model = fake_model_factory([_tc(TOOL_APPROVE, {})])
    graph = build_review_subgraph(model)
    config = {"configurable": {"thread_id": "rev1"}}
    initial = {
        "skill_files": {"SKILL.md": "x"},
        "review_messages": [],
        "revision_count": 0,
        "max_revisions": 10,
        "approved": False,
    }
    graph.invoke(initial, config=config)  # interrupts at present_and_wait
    out = graph.invoke(Command(resume="lgtm"), config=config)
    assert out["approved"] is True


def test_one_revision_then_approve(fake_model_factory):
    model = fake_model_factory([
        _tc(TOOL_REQUEST_REVISION, {"notes": "make description punchier"}),
        _tc(TOOL_PRODUCE_FILES, {"files": [{"path": "SKILL.md", "content": "v2"}]}),
        _tc(TOOL_APPROVE, {}),
    ])
    graph = build_review_subgraph(model)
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
    # Always classify as revision; never approve.
    model = fake_model_factory([
        _tc(TOOL_REQUEST_REVISION, {"notes": "n"}),
        _tc(TOOL_PRODUCE_FILES, {"files": [{"path": "SKILL.md", "content": "v2"}]}),
        _tc(TOOL_REQUEST_REVISION, {"notes": "n"}),
        _tc(TOOL_PRODUCE_FILES, {"files": [{"path": "SKILL.md", "content": "v3"}]}),
    ])
    graph = build_review_subgraph(model)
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
    # Hit max_revisions; loop exits without approval.
    assert out["approved"] is False
    assert out["revision_count"] == 2
```

- [ ] **Step 9.2: Run tests, expect failure**

```bash
pytest tests/test_review_subgraph.py -v
```

- [ ] **Step 9.3: Implement subgraph**

`src/create_skill_agent/subgraphs/review.py`:

```python
"""Review subgraph: present draft, classify feedback, revise if needed."""
from __future__ import annotations
import json
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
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


def build_review_subgraph(model: BaseChatModel):
    classifier = model.bind_tools([ApproveArgs, RequestRevisionArgs])
    reviser = model.bind_tools([ProduceSkillFilesArgs])
    classify_system = SystemMessage(content=load_prompt("classify_system"))
    revise_system = SystemMessage(content=load_prompt("revise_system"))

    def present_and_wait(state: State) -> dict:
        feedback = interrupt({
            "type": "review",
            "files": state.get("skill_files", {}),
            "revision_count": state.get("revision_count", 0),
        })
        if not isinstance(feedback, str) or not feedback.strip():
            feedback = interrupt({
                "type": "review",
                "files": state.get("skill_files", {}),
                "revision_count": state.get("revision_count", 0),
            })
        return {"review_messages": [HumanMessage(content=str(feedback))]}

    def classify_feedback(state: State) -> dict:
        last_user = state["review_messages"][-1]
        response: AIMessage = classifier.invoke([classify_system, last_user])  # type: ignore[assignment]
        if not response.tool_calls:
            return {"approved": False}  # Treat unparsable as revision request.
        name = response.tool_calls[0]["name"]
        if name == TOOL_APPROVE:
            return {"approved": True, "review_messages": [response]}
        return {"approved": False, "review_messages": [response]}

    def revise(state: State) -> dict:
        revision_notes = ""
        for m in reversed(state.get("review_messages", [])):
            if isinstance(m, AIMessage) and m.tool_calls and m.tool_calls[0]["name"] == TOOL_REQUEST_REVISION:
                revision_notes = m.tool_calls[0]["args"].get("notes", "")
                break
        prompt_input = HumanMessage(content=(
            "Revision notes:\n"
            f"{revision_notes}\n\n"
            "Current files:\n"
            f"{json.dumps(state.get('skill_files', {}), indent=2, ensure_ascii=False)}\n\n"
            "Original intent:\n"
            f"{json.dumps(state.get('intent') or {}, indent=2, ensure_ascii=False)}"
        ))
        response: AIMessage = reviser.invoke([revise_system, prompt_input])  # type: ignore[assignment]
        call = next((tc for tc in response.tool_calls or [] if tc["name"] == TOOL_PRODUCE_FILES), None)
        if call is None:
            raise RuntimeError("Reviser did not produce a ProduceSkillFiles tool call")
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
    return builder.compile(checkpointer=InMemorySaver())
```

- [ ] **Step 9.4: Run tests**

```bash
pytest tests/test_review_subgraph.py -v
```

- [ ] **Step 9.5: Commit**

```bash
git add src/create_skill_agent/subgraphs/review.py tests/test_review_subgraph.py
git commit -m "feat: add review subgraph with classify/revise loop"
```

---

## Task 10: persist node

**Files:** Create `src/create_skill_agent/nodes/persist.py`, `tests/test_persist_node.py`

- [ ] **Step 10.1: Write failing tests**

```python
# tests/test_persist_node.py
from pathlib import Path
import pytest
from create_skill_agent.nodes.persist import persist


def test_persist_writes_files(tmp_path):
    state = {
        "output_dir": str(tmp_path),
        "intent": {"name": "demo-skill"},
        "skill_files": {
            "SKILL.md": "hello",
            "scripts/run.py": "print('x')\n",
        },
    }
    out = persist(state)
    assert out["persist_error"] is None
    paths = out["persisted_paths"]
    assert len(paths) == 2
    skill_md = tmp_path / "demo-skill" / "SKILL.md"
    assert skill_md.read_text() == "hello"


def test_persist_skips_when_no_output_dir():
    out = persist({
        "output_dir": None,
        "intent": {"name": "x"},
        "skill_files": {"SKILL.md": "y"},
    })
    assert out["persisted_paths"] == []
    assert out["persist_error"] is None


def test_persist_handles_oserror(tmp_path, monkeypatch):
    state = {
        "output_dir": str(tmp_path),
        "intent": {"name": "demo"},
        "skill_files": {"SKILL.md": "x"},
    }
    def boom(self, *args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(Path, "write_text", boom)
    out = persist(state)
    assert "disk full" in (out["persist_error"] or "")
```

- [ ] **Step 10.2: Run tests, expect failure**

```bash
pytest tests/test_persist_node.py -v
```

- [ ] **Step 10.3: Implement**

`src/create_skill_agent/nodes/persist.py`:

```python
"""Persist node: optionally write skill files to disk."""
from __future__ import annotations
from pathlib import Path
from create_skill_agent.state import State


def persist(state: State) -> dict:
    output_dir = state.get("output_dir")
    if not output_dir:
        return {"persisted_paths": [], "persist_error": None}

    intent = state.get("intent") or {}
    name = intent.get("name") or "unnamed-skill"
    skill_files = state.get("skill_files") or {}
    paths: list[str] = []
    err: str | None = None

    try:
        root = Path(output_dir) / name
        for rel, content in skill_files.items():
            full = root / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content)
            paths.append(str(full.resolve()))
    except OSError as e:
        err = f"{type(e).__name__}: {e}"

    return {"persisted_paths": paths, "persist_error": err}
```

- [ ] **Step 10.4: Run tests**

```bash
pytest tests/test_persist_node.py -v
```

- [ ] **Step 10.5: Commit**

```bash
git add src/create_skill_agent/nodes/persist.py tests/test_persist_node.py
git commit -m "feat: add persist node with optional disk write"
```

---

## Task 11: main graph

**Files:** Create `src/create_skill_agent/graph.py`, `tests/test_graph.py`

- [ ] **Step 11.1: Write failing test**

```python
# tests/test_graph.py
from create_skill_agent.graph import build_graph


def test_build_graph_smoke():
    g = build_graph()
    # Smoke test: graph compiles and exposes expected entry points.
    assert g is not None
    # Graph object should have invoke/ainvoke methods.
    assert hasattr(g, "invoke")
    assert hasattr(g, "ainvoke")


def test_build_graph_with_injected_model(fake_model_factory):
    model = fake_model_factory([])
    g = build_graph(model=model)
    assert g is not None
```

- [ ] **Step 11.2: Run test, expect failure**

```bash
pytest tests/test_graph.py -v
```

- [ ] **Step 11.3: Implement `graph.py`**

```python
"""Top-level graph wiring: interview → generate → review → persist."""
from __future__ import annotations
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from create_skill_agent.config import load_config
from create_skill_agent.llm import make_model
from create_skill_agent.nodes.generate import make_generate_node
from create_skill_agent.nodes.persist import persist
from create_skill_agent.state import State
from create_skill_agent.subgraphs.interview import build_interview_subgraph
from create_skill_agent.subgraphs.review import build_review_subgraph


def build_graph(model: BaseChatModel | None = None):
    """Build and compile the main graph.

    `model` is optional: if omitted, the model is created from env config.
    Pass an explicit model in tests to inject a FakeChatModel.
    """
    if model is None:
        cfg = load_config()
        model = make_model(cfg.model_name)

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
    # No checkpointer here: when run inside LangGraph Server, the platform
    # provides one. For local invocation, callers can wrap with their own.
    return builder.compile()


# Module-level graph object referenced by langgraph.json.
graph = build_graph()
```

- [ ] **Step 11.4: Run tests**

```bash
pytest tests/test_graph.py -v
```

- [ ] **Step 11.5: Commit**

```bash
git add src/create_skill_agent/graph.py tests/test_graph.py
git commit -m "feat: wire main graph (interview → generate → review → persist)"
```

---

## Task 12: end-to-end test (mock LLM)

**Files:** Create `tests/test_end_to_end.py`

- [ ] **Step 12.1: Write E2E test**

```python
# tests/test_end_to_end.py
"""End-to-end test of the full graph using a scripted FakeChatModel."""
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from create_skill_agent.graph import build_graph
from create_skill_agent.tools import (
    TOOL_ASK_QUESTION,
    TOOL_FINALIZE_INTENT,
    TOOL_PRODUCE_FILES,
    TOOL_APPROVE,
)


def _tc(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "x", "type": "tool_call"}])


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


def test_full_flow_one_question_then_approve(fake_model_factory, tmp_path):
    model = fake_model_factory([
        # interview: ask once, then finalize
        _tc(TOOL_ASK_QUESTION, {"text": "What does it do?"}),
        _tc(TOOL_FINALIZE_INTENT, {"intent": INTENT}),
        # generate
        _tc(TOOL_PRODUCE_FILES, {"files": [
            {"path": "SKILL.md", "content": "---\nname: env-helper\ndescription: ...\n---\n# env-helper\n"},
        ]}),
        # review classify: approve
        _tc(TOOL_APPROVE, {}),
    ])

    graph = build_graph(model=model).with_config({"configurable": {"thread_id": "e2e-1"}})
    # Inject checkpointer manually since build_graph doesn't add one.
    # Re-compile with checkpointer for HITL.
    from create_skill_agent.graph import build_graph as bg
    # Simpler path: build via builder + checkpointer here.
    from langgraph.graph import StateGraph, START, END
    from create_skill_agent.state import State
    from create_skill_agent.subgraphs.interview import build_interview_subgraph
    from create_skill_agent.subgraphs.review import build_review_subgraph
    from create_skill_agent.nodes.generate import make_generate_node
    from create_skill_agent.nodes.persist import persist as persist_node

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
    graph = b.compile(checkpointer=InMemorySaver())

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
    # After finalize, generate runs, then review interrupts.
    # Resume with approval.
    final = graph.invoke(Command(resume="lgtm"), config=cfg)

    assert final["approved"] is True
    assert "SKILL.md" in final["skill_files"]
    assert (tmp_path / "env-helper" / "SKILL.md").exists()
```

- [ ] **Step 12.2: Run E2E test**

```bash
pytest tests/test_end_to_end.py -v
```

- [ ] **Step 12.3: Run full test suite**

```bash
pytest -v
```

- [ ] **Step 12.4: Run lint and type-check**

```bash
ruff check src tests
ruff format --check src tests
pyright src
```

- [ ] **Step 12.5: Commit**

```bash
git add tests/test_end_to_end.py
git commit -m "test: add end-to-end mock-LLM test of full graph"
```

---

## Self-Review Checklist (post-implementation)

After all tasks complete, verify against the spec:

1. **Spec §3 architecture** → Task 11 builds `interview → generate → review → persist`. ✓
2. **Spec §4 state schema** → Task 2 defines `State` and `SkillIntent` with all fields. ✓
3. **Spec §5.1 interview** → Task 7 implements ask_or_finalize + wait_answer with tool calling. ✓
4. **Spec §5.2 generate** → Task 8 implements single LLM call with `produce_skill_files` tool. ✓
5. **Spec §5.3 review** → Task 9 implements present/classify/revise with conditional routing. ✓
6. **Spec §5.4 persist** → Task 10 implements optional disk write with error capture. ✓
7. **Spec §6 prompts** → Task 6 produces 4 prompt files. ✓
8. **Spec §7 module structure** → Task 1 + subsequent tasks produce the documented layout. ✓
9. **Spec §8 API contract** → Task 11's `graph` exported via `langgraph.json` (Task 1). ✓
10. **Spec §9 error handling** → retry on transient (Task 5 `make_model`), tool-call retry (Tasks 7, 8), persist error capture (Task 10), max_revisions cap (Task 9). ✓
11. **Spec §10 testing** → Tasks 7-12 produce unit + E2E tests. Integration test (real API) intentionally deferred. ✓

No spec gaps identified.
