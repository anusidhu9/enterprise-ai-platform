from app.core.config import PROJECT_ROOT, Settings


def test_defaults_run_in_mock_mode_without_credentials(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "mock"
    assert settings.anthropic_api_key is None


def test_empty_secret_becomes_none():
    settings = Settings(_env_file=None, anthropic_api_key="", api_auth_key="")
    assert settings.anthropic_api_key is None
    assert settings.api_auth_key is None


def test_secret_is_not_leaked_in_repr():
    settings = Settings(_env_file=None, anthropic_api_key="sk-test-secret")
    assert "sk-test-secret" not in repr(settings)
    assert settings.anthropic_api_key.get_secret_value() == "sk-test-secret"


def test_relative_sqlite_path_resolves_to_project_root():
    settings = Settings(_env_file=None, database_url="sqlite:///./data/x.db")
    assert settings.database_url.startswith("sqlite:///")
    assert PROJECT_ROOT.as_posix() in settings.database_url


def test_cors_origins_parsed():
    settings = Settings(_env_file=None, cors_origins="http://a, http://b ,")
    assert settings.cors_origin_list == ["http://a", "http://b"]
