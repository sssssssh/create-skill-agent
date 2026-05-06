import pytest

from create_skill_agent.llm import load_prompt


@pytest.mark.parametrize(
    "name",
    ["interview_system", "generate_system", "classify_system", "revise_system"],
)
def test_load_real_prompts(name):
    text = load_prompt(name)
    assert len(text) > 50, f"{name} prompt looks too short"


def test_load_prompt_missing_raises():
    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent_prompt_xyz")
