import pytest
from langchain_core.messages import AIMessage

from create_skill_agent.nodes.generate import make_generate_node
from create_skill_agent.tools import TOOL_PRODUCE_FILES


def _files_call(files: list[dict]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": TOOL_PRODUCE_FILES,
                "args": {"files": files},
                "id": "tc1",
                "type": "tool_call",
            }
        ],
    )


BASE_INTENT = {
    "name": "x",
    "description": "y",
    "triggers": [],
    "inputs": "",
    "outputs": "",
    "edge_cases": [],
    "dependencies": [],
    "needs_scripts": True,
    "needs_references": False,
    "needs_assets": False,
}


def test_generate_writes_skill_files(fake_model_factory):
    model = fake_model_factory(
        [
            _files_call(
                [
                    {"path": "SKILL.md", "content": "---\nname: x\ndescription: y\n---\n"},
                    {"path": "scripts/run.py", "content": "print('hi')\n"},
                ]
            )
        ]
    )
    node = make_generate_node(model)
    out = node({"intent": BASE_INTENT, "interview_messages": []})
    assert "SKILL.md" in out["skill_files"]
    assert out["skill_files"]["scripts/run.py"] == "print('hi')\n"
    assert out["revision_count"] == 0


def test_generate_raises_when_skill_md_missing(fake_model_factory):
    model = fake_model_factory(
        [_files_call([{"path": "scripts/run.py", "content": "print(1)"}])]
    )
    node = make_generate_node(model)
    with pytest.raises(RuntimeError, match="SKILL.md"):
        node({"intent": BASE_INTENT, "interview_messages": []})
