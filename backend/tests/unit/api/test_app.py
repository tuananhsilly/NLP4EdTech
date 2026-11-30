import threading
import time
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from learning_agent.api.app import create_app
from learning_agent.chat.answer import Answer, Citation
from learning_agent.chat.checks import Flag
from learning_agent.kb.retrieval import Hit

type MakeHit = Callable[..., Hit]


def _answered(make_hit: MakeHit) -> Answer:
    hits = [
        make_hit("m1:a", "Multiply the numerators.", ["frac.mul"], "Multiply Fractions"),
        make_hit("m1:b", "Simplify first.", ["frac.simplify"], "Simplify Fractions"),
    ]
    return Answer(
        status="answered",
        reason=None,
        text_vi="Em nhân tử với tử [2] và mẫu với mẫu [1].",
        citations=[
            Citation(2, "m1:b", "Simplify Fractions", "Prealgebra 2e", "OpenStax", "CC"),
            Citation(1, "m1:a", "Multiply Fractions", "Prealgebra 2e", "OpenStax", "CC"),
        ],
        sources=hits,
        flags=[Flag("uncited_sentence", "Chúc em học tốt nhé!")],
        top_cosine=0.71,
        prompt_version="v1",
        input_hash="ab" * 32,
    )


def _refused() -> Answer:
    return Answer("refused", "out_of_scope", "Mình chưa có tài liệu.", [], [], [], 0.3, "v1", None)


def _client(responder: Callable[[str], Answer], db_ok: bool = True) -> TestClient:
    return TestClient(create_app(responder, ping_db=lambda: db_ok))


def test_an_answer_keeps_citations_and_sources_in_order(make_hit: MakeHit) -> None:
    asked: list[str] = []

    def responder(question: str) -> Answer:
        asked.append(question)
        return _answered(make_hit)

    response = _client(responder).post("/api/ask", json={"question": "Nhân phân số?"})
    assert response.status_code == 200
    body = response.json()
    assert asked == ["Nhân phân số?"]
    assert (body["status"], body["reason"]) == ("answered", None)
    assert body["cited"] == [2, 1]  # order of first appearance, as chat.answer gives it
    assert [(s["n"], s["chunk_id"]) for s in body["sources"]] == [(1, "m1:a"), (2, "m1:b")]
    first = body["sources"][0]
    assert first["text"] == "Multiply the numerators."
    assert first["attribution"] == "OpenStax Prealgebra 2e, CC BY-NC-SA 4.0"
    assert body["flags"] == [{"kind": "uncited_sentence", "detail": "Chúc em học tốt nhé!"}]
    assert body["top_cosine"] == 0.71 and body["prompt_version"] == "v1"
    assert isinstance(body["latency_ms"], int) and body["latency_ms"] >= 0


def test_the_response_hides_retrieval_internals_and_the_llm_hash(make_hit: MakeHit) -> None:
    text = _client(lambda _: _answered(make_hit)).post("/api/ask", json={"question": "q"}).text
    for internal in ("rrf_score", "dense_rank", "dense_cosine", "lexical", "input_hash", "abab"):
        assert internal not in text


def test_a_refusal_is_a_normal_response() -> None:
    response = _client(lambda _: _refused()).post("/api/ask", json={"question": "Thủ đô?"})
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["reason"]) == ("refused", "out_of_scope")
    assert body["cited"] == [] and body["sources"] == []


@pytest.mark.parametrize(
    "payload", [{}, {"question": 3}, {"question": "q", "extra": 1}, {"text": "q"}]
)
def test_malformed_requests_are_rejected_before_answering(payload: dict[str, Any]) -> None:
    def responder(question: str) -> Answer:
        raise AssertionError("must not be called")

    assert _client(responder).post("/api/ask", json=payload).status_code == 422


def test_a_database_outage_is_a_503() -> None:
    def responder(question: str) -> Answer:
        raise psycopg.OperationalError("connection refused")

    response = _client(responder).post("/api/ask", json={"question": "q"})
    assert response.status_code == 503
    assert "database" in response.json()["detail"]


def test_questions_are_answered_one_at_a_time() -> None:
    # One GPU model and one demo user: a second request waits for the first (R9 plan)
    running = 0
    peak = 0
    guard = threading.Lock()

    def responder(question: str) -> Answer:
        nonlocal running, peak
        with guard:
            running += 1
            peak = max(peak, running)
        time.sleep(0.05)
        with guard:
            running -= 1
        return _refused()

    client = _client(responder)
    threads = [
        threading.Thread(target=lambda: client.post("/api/ask", json={"question": "q"}))
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1


@pytest.mark.parametrize("db_ok", [True, False])
def test_health_reports_the_database(db_ok: bool) -> None:
    response = _client(lambda _: _refused(), db_ok=db_ok).get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"db": db_ok}
