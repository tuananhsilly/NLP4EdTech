"""Start-up checks of the real responder that need neither the database nor the model."""

import pytest

from learning_agent.api.runtime import StartupError, build_responder, ping_db
from learning_agent.config import DEFAULT_CONFIG, load_settings
from learning_agent.llm.errors import LLMConfigError

SETTINGS = load_settings(DEFAULT_CONFIG)
UNREACHABLE = "postgresql://nobody@127.0.0.1:1/none?connect_timeout=1"


def test_a_missing_api_key_stops_the_server_before_anything_loads() -> None:
    # tests/conftest.py removes LLM_API_KEY, and the default mode calls the provider
    assert SETTINGS.llm.mode == "live"
    with pytest.raises(LLMConfigError, match="LLM_API_KEY"):
        build_responder(SETTINGS)


def test_an_unreachable_database_stops_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", UNREACHABLE)
    replay = SETTINGS.model_copy(update={"llm": SETTINGS.llm.model_copy(update={"mode": "replay"})})
    with pytest.raises(StartupError, match="docker compose up"):
        build_responder(replay)


@pytest.mark.parametrize("url", [None, UNREACHABLE])
def test_ping_reports_an_unusable_database(
    monkeypatch: pytest.MonkeyPatch, url: str | None
) -> None:
    if url is None:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("DATABASE_URL", url)
    assert ping_db() is False
