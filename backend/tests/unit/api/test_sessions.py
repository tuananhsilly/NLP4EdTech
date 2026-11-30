"""M4 endpoints of learning sessions: a full session over HTTP, errors, and no answer key."""

import json
from typing import Any

from fastapi.testclient import TestClient

from learning_agent.api.app import create_app
from learning_agent.chat.answer import Answer
from learning_agent.config import load_settings
from learning_agent.domain import load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.domain.skills import DEFAULT_SKILLS
from learning_agent.itembank import build_bank
from learning_agent.orchestrator import MemoryEventStore, Tutor
from learning_agent.spec.schema import MultipleChoiceSpec
from learning_agent.spec.templates import display

SETTINGS = load_settings()
SKILLS = load_skills(DEFAULT_SKILLS)
CATALOG = load_misconceptions(DEFAULT_MISCONCEPTIONS, SKILLS)
BANK = build_bank(CATALOG, SKILLS)


def _unused(question: str) -> Answer:
    raise AssertionError


def _client(with_tutor: bool = True) -> TestClient:
    tutor = Tutor(BANK, CATALOG, SKILLS, MemoryEventStore(), SETTINGS.learner, SETTINGS.policy)
    return TestClient(
        create_app(_unused, ping_db=lambda: True, tutor=tutor if with_tutor else None)
    )


def _no_key(body: dict[str, Any]) -> None:
    text = json.dumps(body)
    for secret in ("answer_key", "option_misconception", "correct_id", '"model"'):
        assert secret not in text


def _right(activity_id: str) -> str:
    spec = BANK.get(activity_id)
    if isinstance(spec, MultipleChoiceSpec):
        return spec.answer_key.correct_id
    return display(spec.answer_key.value, spec.payload.expected_form)


def test_a_whole_session_over_http_never_sends_the_answer_key() -> None:
    client = _client()
    body = client.post("/api/sessions").json()
    sid = body["session_id"]
    for _ in range(60):
        _no_key(body)
        if body["activity"] is None:
            break
        aid = body["activity"]["id"]
        response = client.post(
            f"/api/sessions/{sid}/responses", json={"activity_id": aid, "answer": _right(aid)}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["feedback"]["correct"]
    assert body["decision"]["branch"] == "done"
    current = client.get(f"/api/sessions/{sid}").json()
    _no_key(current)
    assert current["activity"] is None and current["answered"] == body["answered"]


def test_errors_are_http_statuses() -> None:
    client = _client()
    sid = client.post("/api/sessions").json()["session_id"]
    wrong = {"activity_id": "t.mul.mc.000", "answer": "A"}
    assert client.post(f"/api/sessions/{sid}/responses", json=wrong).status_code == 409
    assert client.post("/api/sessions/nope/responses", json=wrong).status_code == 404
    assert client.get("/api/sessions/nope").status_code == 404
    too_long = {"activity_id": "x", "answer": "1" * 51}
    assert client.post(f"/api/sessions/{sid}/responses", json=too_long).status_code == 422
    assert _client(with_tutor=False).post("/api/sessions").status_code == 503
