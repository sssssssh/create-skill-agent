"""Model factory and prompt loader."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


def make_model(
    model_name: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
) -> BaseChatModel:
    """Build a chat model from a langchain `init_chat_model` string.

    Example values: `"anthropic:claude-sonnet-4-6"`, `"openai:gpt-4o"`,
    `"openai:deepseek-chat"` (with `base_url=https://api.deepseek.com/v1`).

    `base_url` and `api_key` are optional overrides for OpenAI-protocol
    compatible providers (DeepSeek, Together, vLLM, OpenRouter, ...). When
    set, they are forwarded as kwargs to the provider's chat-model class.

    Provider SDKs (Anthropic, OpenAI) ship with built-in retry on transient
    errors, so we don't wrap the model in `with_retry()` here — that wrapper
    returns a `RunnableRetry` which doesn't expose `bind_tools`.
    """
    # `init_chat_model` is heavily overloaded; pyright can't disambiguate
    # provider-specific kwargs forwarded via **kwargs, so we pass them
    # explicitly here rather than splatting a dict.
    if base_url and api_key:
        return init_chat_model(model_name, base_url=base_url, api_key=api_key)
    if base_url:
        return init_chat_model(model_name, base_url=base_url)
    if api_key:
        return init_chat_model(model_name, api_key=api_key)
    return init_chat_model(model_name)


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Load a packaged prompt by stem (e.g. ``"interview_system"``)."""
    resource = files("create_skill_agent.prompts").joinpath(f"{name}.md")
    if not resource.is_file():
        raise FileNotFoundError(f"prompt not found: {name}.md")
    return resource.read_text(encoding="utf-8")
