from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from learning_agent.config import DEFAULT_CONFIG, LLMSettings, load_settings
from learning_agent.llm.request import SCHEMA_INSTRUCTION, LLMRequest, build_body, input_hash

SETTINGS = load_settings(DEFAULT_CONFIG).llm


class Answer(BaseModel):
    text_vi: str
    citations: list[int]


class OtherAnswer(BaseModel):
    text_vi: str


def make_request(content: str = "Rút gọn 6/8 thế nào?") -> LLMRequest:
    return LLMRequest.model_validate(
        {
            "call_site": "chat.answer",
            "prompt_version": "v1",
            "messages": [
                {"role": "system", "content": "Trả lời bằng tiếng Việt."},
                {"role": "user", "content": content},
            ],
        }
    )


def settings(**changes: Any) -> LLMSettings:
    return SETTINGS.model_copy(update=changes)


def key(request: LLMRequest, schema: type[BaseModel], s: LLMSettings) -> str:
    return input_hash(s.base_url, build_body(request, schema, s))


def test_schema_mode_sends_the_pydantic_schema_as_response_format() -> None:
    body = build_body(make_request(), Answer, settings(json_mode="schema"))
    assert body["model"] == SETTINGS.model
    assert body["messages"][1] == {"role": "user", "content": "Rút gọn 6/8 thế nào?"}
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "Answer", "schema": Answer.model_json_schema()},
    }


def test_object_mode_puts_the_schema_in_a_leading_system_message() -> None:
    body = build_body(make_request(), Answer, settings(json_mode="object"))
    assert body["response_format"] == {"type": "json_object"}
    first = body["messages"][0]
    assert first["role"] == "system"
    assert first["content"].startswith(SCHEMA_INSTRUCTION)
    assert '"citations"' in first["content"]
    assert len(body["messages"]) == 3


def test_unset_sampling_fields_are_left_out_of_the_body() -> None:
    body = build_body(make_request(), Answer, settings(temperature=None, reasoning_effort=None))
    assert "temperature" not in body
    assert "reasoning_effort" not in body
    body = build_body(make_request(), Answer, settings(temperature=0.0, reasoning_effort="low"))
    assert body["temperature"] == 0.0
    assert body["reasoning_effort"] == "low"


def test_same_request_same_hash() -> None:
    first = key(make_request(), Answer, SETTINGS)
    assert first == key(make_request(), Answer, SETTINGS)
    assert len(first) == 64


@pytest.mark.parametrize(
    ("request_", "schema", "s"),
    [
        (make_request("Rút gọn 6/9 thế nào?"), Answer, SETTINGS),
        (make_request(), OtherAnswer, SETTINGS),
        (make_request(), Answer, settings(model="another-model")),
        (make_request(), Answer, settings(temperature=0.5)),
        (make_request(), Answer, settings(reasoning_effort="high")),
        (make_request(), Answer, settings(json_mode="object")),
        (make_request(), Answer, settings(base_url="https://other.example/v1/")),
    ],
    ids=["message", "schema", "model", "temperature", "reasoning", "json_mode", "endpoint"],
)
def test_anything_that_can_change_the_answer_changes_the_hash(
    request_: LLMRequest, schema: type[BaseModel], s: LLMSettings
) -> None:
    assert key(request_, schema, s) != key(make_request(), Answer, SETTINGS)


def test_transport_settings_and_log_links_do_not_change_the_hash() -> None:
    base = key(make_request(), Answer, SETTINGS)
    assert key(make_request(), Answer, settings(timeout_s=1, max_retries=0, mode="replay")) == base
    linked = make_request().model_copy(update={"ref_type": "session", "ref_id": "42"})
    assert key(linked, Answer, SETTINGS) == base
    # a trailing slash on the endpoint is not a different endpoint
    assert key(make_request(), Answer, settings(base_url=SETTINGS.base_url.rstrip("/"))) == base


@pytest.mark.parametrize(
    "changes",
    [
        {"call_site": "Chat.Answer"},
        {"call_site": "../chat"},
        {"call_site": "chat/answer"},
        {"prompt_version": "1"},
        {"messages": []},
        {"messages": [{"role": "tool", "content": "x"}]},
        {"messages": [{"role": "user", "content": ""}]},
    ],
)
def test_malformed_requests_are_rejected(changes: dict[str, Any]) -> None:
    data = make_request().model_dump() | changes
    with pytest.raises(ValidationError):
        LLMRequest.model_validate(data)
