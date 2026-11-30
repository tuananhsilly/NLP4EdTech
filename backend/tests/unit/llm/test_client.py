"""LLMClient against a fake provider (httpx2.MockTransport): no network, no API key."""

import json
import time
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel

from learning_agent.config import DEFAULT_CONFIG, LLMSettings, load_settings
from learning_agent.llm.client import BACKEND_DIR, LLMClient, MemoryCallLog, Mode
from learning_agent.llm.errors import (
    LLMConfigError,
    LLMOutputInvalid,
    LLMUnavailable,
    ReplayMissing,
)
from learning_agent.llm.request import LLMRequest, build_body

KEY = "test-key-0123456789"
VALID = '{"text_vi": "Chia cả tử và mẫu cho 2.", "citations": [1]}'


class Answer(BaseModel):
    text_vi: str
    citations: list[int]


REQUEST = LLMRequest.model_validate(
    {
        "call_site": "chat.answer",
        "prompt_version": "v1",
        "messages": [{"role": "user", "content": "Rút gọn 6/8 thế nào?"}],
        "ref_type": "test",
        "ref_id": "1",
    }
)


def completion(
    content: str | None, *, usage: bool = True, total_tokens: int = 18
) -> httpx2.Response:
    body: dict[str, Any] = {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "gemini-reported",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
    }
    if usage:
        body["usage"] = {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": total_tokens,
        }
    return httpx2.Response(200, json=body)


def error(status: int) -> httpx2.Response:
    # retry-after-ms: the SDK waits 1 ms between retries instead of its exponential backoff
    return httpx2.Response(
        status, headers={"retry-after-ms": "1"}, json={"error": {"message": "nope"}}
    )


class FakeProvider:
    """Answers every request with the next response (the last one repeats); keeps the requests."""

    def __init__(self, *responses: httpx2.Response | Exception) -> None:
        self.responses = responses
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        response = self.responses[min(len(self.requests), len(self.responses)) - 1]
        if isinstance(response, Exception):
            raise response
        return response

    def http_client(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self))


@pytest.fixture
def settings(tmp_path: Path) -> LLMSettings:
    return load_settings(DEFAULT_CONFIG).llm.model_copy(
        update={"replay_dir": tmp_path, "max_retries": 2}
    )


def make_client(
    settings: LLMSettings, provider: FakeProvider | None, log: MemoryCallLog, mode: Mode
) -> LLMClient:
    return LLMClient(
        settings,
        api_key=KEY if provider else None,
        call_log=log,
        mode=mode,
        http_client=provider.http_client() if provider else None,
    )


def test_live_call_sends_the_hashed_body_and_returns_the_validated_answer(
    settings: LLMSettings,
) -> None:
    provider, log = FakeProvider(completion(VALID)), MemoryCallLog()
    result = make_client(settings, provider, log, "live").structured(REQUEST, Answer)

    assert result.value == Answer(text_vi="Chia cả tử và mẫu cho 2.", citations=[1])
    assert (result.model, result.mode, result.tokens_in, result.tokens_out) == (
        "gemini-reported",
        "live",
        11,
        7,
    )
    [sent] = provider.requests
    assert str(sent.url) == settings.base_url + "chat/completions"
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(sent.content) == build_body(REQUEST, Answer, settings)  # what was hashed
    [record] = log.records
    assert record.ok and record.error is None
    assert (record.call_site, record.prompt_version, record.input_hash) == (
        "chat.answer",
        "v1",
        result.input_hash,
    )
    assert (record.ref_type, record.ref_id, record.mode) == ("test", "1", "live")
    assert not any(settings.replay_dir.iterdir())  # live mode records nothing


def test_missing_usage_gives_unknown_token_counts(settings: LLMSettings) -> None:
    provider = FakeProvider(completion(VALID, usage=False))
    result = make_client(settings, provider, MemoryCallLog(), "live").structured(REQUEST, Answer)
    assert (result.tokens_in, result.tokens_out) == (None, None)


def test_hidden_reasoning_tokens_count_as_output(settings: LLMSettings) -> None:
    # Gemini reports reasoning only through total_tokens (R7 smoke: 13 + 44 of 616)
    provider = FakeProvider(completion(VALID, total_tokens=611))
    result = make_client(settings, provider, MemoryCallLog(), "live").structured(REQUEST, Answer)
    assert (result.tokens_in, result.tokens_out) == (11, 600)


def test_recorded_answer_replays_without_network_or_key(settings: LLMSettings) -> None:
    provider = FakeProvider(completion(VALID))
    recorded = make_client(settings, provider, MemoryCallLog(), "record").structured(
        REQUEST, Answer
    )
    fixture = settings.replay_dir / "chat.answer" / f"{recorded.input_hash}.json"
    assert fixture.is_file()

    log = MemoryCallLog()
    replayed = make_client(settings, None, log, "replay").structured(REQUEST, Answer)
    assert replayed.value == recorded.value
    assert (replayed.input_hash, replayed.tokens_in, replayed.mode) == (
        recorded.input_hash,
        11,
        "replay",
    )
    assert len(provider.requests) == 1  # only the recording call
    assert log.records[0].ok and log.records[0].mode == "replay"


def test_replay_never_falls_back_to_the_network(settings: LLMSettings) -> None:
    log = MemoryCallLog()
    with pytest.raises(ReplayMissing) as caught:
        make_client(settings, None, log, "replay").structured(REQUEST, Answer)
    assert caught.value.path.parent == settings.replay_dir / "chat.answer"
    assert caught.value.input_hash in str(caught.value)
    [record] = log.records
    assert not record.ok and record.error is not None and record.error.startswith("ReplayMissing")


@pytest.mark.parametrize(
    "content",
    ["{not json", '{"text_vi": "thiếu citations"}', '{"text_vi": 3, "citations": []}', "", None],
    ids=["not-json", "missing-field", "wrong-type", "empty", "null"],
)
def test_invalid_answers_raise_and_are_logged(settings: LLMSettings, content: str | None) -> None:
    log = MemoryCallLog()
    with pytest.raises(LLMOutputInvalid) as caught:
        make_client(settings, FakeProvider(completion(content)), log, "live").structured(
            REQUEST, Answer
        )
    assert caught.value.raw == (content or "")
    if not content:
        assert "empty answer" in str(caught.value)  # clearer than Pydantic's JSON error
    [record] = log.records
    assert not record.ok and record.tokens_in == 11  # the provider did answer


def test_an_invalid_answer_is_recorded_and_replayed_as_invalid(settings: LLMSettings) -> None:
    provider = FakeProvider(completion("{not json"))
    with pytest.raises(LLMOutputInvalid):
        make_client(settings, provider, MemoryCallLog(), "record").structured(REQUEST, Answer)
    with pytest.raises(LLMOutputInvalid) as caught:
        make_client(settings, None, MemoryCallLog(), "replay").structured(REQUEST, Answer)
    assert caught.value.raw == "{not json"


def test_server_errors_are_retried_then_reported(settings: LLMSettings) -> None:
    provider, log = FakeProvider(error(500)), MemoryCallLog()
    with pytest.raises(LLMUnavailable, match="HTTP 500"):
        make_client(settings, provider, log, "live").structured(REQUEST, Answer)
    assert len(provider.requests) == 1 + settings.max_retries
    assert not log.records[0].ok and log.records[0].tokens_in is None


def test_a_retry_that_succeeds_is_an_ordinary_answer(settings: LLMSettings) -> None:
    provider = FakeProvider(error(429), completion(VALID))
    result = make_client(settings, provider, MemoryCallLog(), "live").structured(REQUEST, Answer)
    assert result.value.citations == [1]
    assert len(provider.requests) == 2


def test_authentication_errors_are_not_retried(settings: LLMSettings) -> None:
    provider = FakeProvider(error(401))
    with pytest.raises(LLMUnavailable, match="HTTP 401"):
        make_client(settings, provider, MemoryCallLog(), "live").structured(REQUEST, Answer)
    assert len(provider.requests) == 1


def test_connection_errors_are_retried_with_backoff_then_reported(
    settings: LLMSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No response means no retry-after header: the SDK sleeps its own backoff, recorded here.
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    provider = FakeProvider(httpx2.ConnectError("refused"))
    with pytest.raises(LLMUnavailable, match="cannot reach"):
        make_client(settings, provider, MemoryCallLog(), "live").structured(REQUEST, Answer)
    assert len(provider.requests) == 1 + settings.max_retries
    assert len(sleeps) == settings.max_retries and all(s > 0 for s in sleeps)


def test_timeouts_say_the_provider_was_slow_not_unreachable(
    settings: LLMSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)  # skip the SDK's real backoff
    provider = FakeProvider(httpx2.ReadTimeout("timed out"))
    with pytest.raises(LLMUnavailable, match=r"no answer from .* within 15 s"):
        make_client(settings, provider, MemoryCallLog(), "live").structured(REQUEST, Answer)


@pytest.mark.parametrize("mode", ["live", "record"])
def test_calling_modes_need_an_api_key(settings: LLMSettings, mode: Mode) -> None:
    with pytest.raises(LLMConfigError, match="LLM_API_KEY"):
        LLMClient(settings, api_key=None, call_log=MemoryCallLog(), mode=mode)
    with pytest.raises(LLMConfigError):
        LLMClient(settings, api_key="", call_log=MemoryCallLog(), mode=mode)


def test_from_env_reads_the_key(settings: LLMSettings, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(LLMConfigError):  # tests/conftest.py removed it
        LLMClient.from_env(settings, call_log=MemoryCallLog(), mode="live")
    monkeypatch.setenv("LLM_API_KEY", KEY)
    assert LLMClient.from_env(settings, call_log=MemoryCallLog(), mode="live").mode == "live"


def test_mode_defaults_to_the_config_and_relative_replay_dir_is_under_backend() -> None:
    settings = load_settings(DEFAULT_CONFIG).llm.model_copy(update={"mode": "replay"})
    client = LLMClient(settings, api_key=None, call_log=MemoryCallLog())
    assert client.mode == "replay"
    assert client.store.root == BACKEND_DIR / "tests" / "fixtures" / "llm_replay"


def test_the_key_never_reaches_fixtures_logs_or_errors(settings: LLMSettings) -> None:
    log = MemoryCallLog()
    texts: list[str] = []
    for provider in (FakeProvider(completion("{not json")), FakeProvider(error(401))):
        with pytest.raises((LLMOutputInvalid, LLMUnavailable)) as caught:
            make_client(settings, provider, log, "record").structured(REQUEST, Answer)
        texts.append(str(caught.value))
    texts += [p.read_text(encoding="utf-8") for p in settings.replay_dir.rglob("*.json")]
    texts += [repr(r) for r in log.records]
    assert len(texts) == 5
    assert not any(KEY in text for text in texts)
