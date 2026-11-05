"""The API end to end: real responder, KB and model, with the Gemini answers recorded in R8.

The LLM runs in replay mode on the fixtures of tests/fixtures/llm_replay/chat.answer/: the API
sends the LLM the same request as `chat.ask`, so the same fixtures answer it and no request
leaves the machine. Calls are logged in memory, not in llm_call_log. Skipped when the database
is down, the KB is not ingested or the model is not cached.
"""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from learning_agent.api.app import create_app
from learning_agent.api.runtime import StartupError, build_responder, ping_db
from learning_agent.config import DEFAULT_CONFIG, Settings, load_settings
from learning_agent.kb import store
from learning_agent.llm.client import MemoryCallLog

SETTINGS: Settings = load_settings(DEFAULT_CONFIG)
REPLAY = SETTINGS.model_copy(update={"llm": SETTINGS.llm.model_copy(update={"mode": "replay"})})


def _model_is_cached() -> bool:  # same check as tests/unit/kb/test_embedder.py
    from huggingface_hub import try_to_load_from_cache

    s = SETTINGS.embedding
    return isinstance(try_to_load_from_cache(s.model_id, "config.json", revision=s.revision), str)


pytestmark = pytest.mark.skipif(
    not _model_is_cached(), reason="model not downloaded (run kb.ingest once)"
)


@pytest.fixture(scope="module")
def api() -> Iterator[tuple[MemoryCallLog, TestClient]]:
    log = MemoryCallLog()

    def in_memory(conn: store.Connection) -> MemoryCallLog:
        return log

    try:
        responder = build_responder(REPLAY, call_log=in_memory)
    except StartupError as e:
        pytest.skip(str(e))
    yield log, TestClient(create_app(responder, ping_db=ping_db))


@pytest.mark.parametrize(
    ("question", "must_cite"),
    [
        ("Làm sao rút gọn phân số?", {"m81286:fs-id1578323", "m81286:eip-758"}),
        ("Số nghịch đảo của phân số là gì?", {"m81286:fs-id2946118"}),
    ],
)
def test_recorded_answers_come_back_with_their_sources(
    api: tuple[MemoryCallLog, TestClient], question: str, must_cite: set[str]
) -> None:
    log, client = api
    response = client.post("/api/ask", json={"question": question})
    assert response.status_code == 200
    body = response.json()
    if body["reason"] == "llm_error":  # a missing fixture becomes a fallback: show why
        pytest.fail(f"no recorded answer: {log.records[-1].error}")
    assert (body["status"], body["reason"]) == ("answered", None)
    by_n = {s["n"]: s for s in body["sources"]}
    cited = {by_n[n]["chunk_id"] for n in body["cited"]}
    assert cited & must_cite, f"expected one of {must_cite}, got {cited}"
    for n in body["cited"]:
        assert f"[{n}]" in body["text_vi"]
        assert "Prealgebra 2e" in by_n[n]["attribution"] and by_n[n]["text"]
    assert log.records[-1].mode == "replay" and log.records[-1].ok


def test_out_of_scope_questions_are_refused_without_the_llm(
    api: tuple[MemoryCallLog, TestClient],
) -> None:
    log, client = api
    calls = len(log.records)
    body = client.post("/api/ask", json={"question": "Thủ đô của Pháp là gì?"}).json()
    assert (body["status"], body["reason"]) == ("refused", "out_of_scope")
    assert body["sources"] == [] and len(log.records) == calls


# The offline demo script of the README (python -m learning_agent.api --replay): each question
# shows one layer of the pipeline. A failure here means the recordings expired: record again.
DEMO = [
    ("Muốn nhân hai phân số ta làm thế nào?", "answered", None),
    ("Làm sao rút gọn phân số?", "answered", None),  # glossary: "phân số bằng nhau"
    ("Số nghịch đảo của phân số là gì?", "answered", None),  # R4's failure case
    ("Làm sao đổi hỗn số thành phân số lớn hơn hoặc bằng 1?", "answered", None),
    ("Thủ đô của Pháp là gì?", "refused", "out_of_scope"),  # τ, no LLM call
    ("Làm sao giải phương trình x + 5 = 12?", "refused", "not_in_sources"),  # the LLM refuses
]


@pytest.mark.parametrize(("question", "status", "reason"), DEMO)
def test_the_offline_demo_answers_every_question_of_its_script(
    api: tuple[MemoryCallLog, TestClient], question: str, status: str, reason: str | None
) -> None:
    log, client = api
    body = client.post("/api/ask", json={"question": question}).json()
    if body["reason"] == "llm_error":
        pytest.fail(f"no recorded answer: {log.records[-1].error}")
    assert (body["status"], body["reason"]) == (status, reason)
    assert (body["cited"] != []) == (status == "answered")


def test_health_sees_the_database(api: tuple[MemoryCallLog, TestClient]) -> None:
    assert api[1].get("/api/health").json() == {"db": True}
