import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "frontend"))

import api_client  # noqa: E402


def test_settings_fall_back_to_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nBACKEND_URL="http://api.internal:9000/"\nAPI_AUTH_KEY=s3cret  # shared\n')
    monkeypatch.setattr(api_client, "ENV_FILE", env)
    api_client._dotenv.cache_clear()
    monkeypatch.delenv("BACKEND_URL", raising=False)
    monkeypatch.delenv("API_AUTH_KEY", raising=False)
    try:
        assert api_client.backend_url() == "http://api.internal:9000"
        assert api_client.setting("API_AUTH_KEY") == "s3cret"
        monkeypatch.setenv("BACKEND_URL", "http://override:1")  # process env wins
        assert api_client.backend_url() == "http://override:1"
    finally:
        api_client._dotenv.cache_clear()


def test_api_error_describe_lists_field_errors():
    err = api_client.ApiError("Request validation failed.",
                              details={"errors": [{"field": "topic", "message": "Field required"}, "plain"]})
    assert err.describe() == "Request validation failed.\n- topic: Field required\n- plain"


def test_fmt_duration_switches_to_seconds():
    from components.ui import fmt_duration

    assert fmt_duration(None) == "0 ms"
    assert fmt_duration(850.4) == "850 ms"
    assert fmt_duration(10_679) == "10.7 s"
    assert fmt_duration(64_265) == "64.3 s"
