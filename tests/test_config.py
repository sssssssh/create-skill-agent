from create_skill_agent.config import load_config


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


def test_load_config_empty_output_dir_normalized_to_none(monkeypatch):
    monkeypatch.setenv("SKILL_AGENT_OUTPUT_DIR", "")
    cfg = load_config()
    assert cfg.output_dir is None


def test_load_config_base_url_and_api_key(monkeypatch):
    monkeypatch.setenv("SKILL_AGENT_MODEL", "openai:deepseek-chat")
    monkeypatch.setenv("SKILL_AGENT_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("SKILL_AGENT_API_KEY", "sk-fake")
    cfg = load_config()
    assert cfg.base_url == "https://api.deepseek.com/v1"
    assert cfg.api_key == "sk-fake"


def test_load_config_base_url_default_none(monkeypatch):
    monkeypatch.delenv("SKILL_AGENT_BASE_URL", raising=False)
    monkeypatch.delenv("SKILL_AGENT_API_KEY", raising=False)
    cfg = load_config()
    assert cfg.base_url is None
    assert cfg.api_key is None
