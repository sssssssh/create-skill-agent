import pytest

from create_skill_agent.llm import load_prompt, make_model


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


def test_make_model_forwards_base_url_and_api_key():
    """OpenAI-protocol providers (DeepSeek, etc.) need base_url + api_key."""
    model = make_model(
        "openai:deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-fake",
    )
    # Underlying ChatOpenAI exposes these as attributes; verify they round-tripped.
    assert str(getattr(model, "openai_api_base", "")) == "https://api.deepseek.com/v1"
    secret = getattr(model, "openai_api_key", None)
    # ChatOpenAI wraps the key in pydantic SecretStr; unwrap if needed.
    actual_key = secret.get_secret_value() if hasattr(secret, "get_secret_value") else secret
    assert actual_key == "sk-fake"


def test_make_model_without_overrides_uses_provider_defaults():
    """When base_url/api_key aren't provided we don't pass them, so the SDK
    falls back to its own env vars / defaults. We just verify the call doesn't
    error out and produces a chat model."""
    import os

    # Provide a fake key so ChatOpenAI doesn't raise during construction.
    os.environ.setdefault("OPENAI_API_KEY", "sk-test-fallback")
    model = make_model("openai:gpt-4o")
    assert model is not None
