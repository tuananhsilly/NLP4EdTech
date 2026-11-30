from pathlib import Path

import httpx2
import pytest

from learning_agent.config import DEFAULT_CONFIG, load_settings
from learning_agent.llm.client import LLMClient, MemoryCallLog
from learning_agent.llm.smoke import CALL_SITE, format_result, main, run_smoke


def provider(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gemini-reported",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"answer_vi": "Là a/b."}'},
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
        },
    )


def test_smoke_call_is_logged_under_its_call_site_and_formatted(tmp_path: Path) -> None:
    settings = load_settings(DEFAULT_CONFIG).llm.model_copy(update={"replay_dir": tmp_path})
    log = MemoryCallLog()
    client = LLMClient(
        settings,
        api_key="k",
        call_log=log,
        mode="live",
        http_client=httpx2.Client(transport=httpx2.MockTransport(provider)),
    )
    result = run_smoke(client, "Phân số là gì?")
    assert result.value.answer_vi == "Là a/b."
    assert log.records[0].call_site == CALL_SITE
    text = format_result(result)
    assert text.startswith("Là a/b.\n")
    assert "tokens in 30 / out 5" in text and result.input_hash in text


def test_main_without_a_key_fails_before_any_call(capsys: pytest.CaptureFixture[str]) -> None:
    # tests/conftest.py removed LLM_API_KEY, so the client cannot be built
    assert main(["Phân số là gì?", "--no-log"]) == 1
    assert "LLM_API_KEY is not set" in capsys.readouterr().err
