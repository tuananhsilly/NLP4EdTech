"""A request to the LLM, the exact body sent to the provider, and its hash (the replay key).

The hash covers the endpoint and every field of the body (model, messages, response format,
sampling settings), so any change that can change the answer also changes the key, and a
recorded answer is never replayed for a different request. The API key, timeout and retry
count are not part of the body and do not affect the hash.
"""

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from learning_agent.config import LLMSettings

type JsonDict = dict[str, Any]

# Used as a directory name of the replay store: dotted lowercase words, e.g. "chat.answer".
CALL_SITE_PATTERN = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$"

# json_mode "object": the provider only guarantees a JSON object, so the schema goes in the prompt.
SCHEMA_INSTRUCTION = "Reply with a single JSON object that conforms to this JSON Schema:\n"


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class LLMRequest(BaseModel):
    """What a call site asks for; `ref_type` / `ref_id` only link the call log to a record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_site: str = Field(pattern=CALL_SITE_PATTERN)
    prompt_version: str = Field(pattern=r"^v[0-9]+$")
    messages: tuple[Message, ...] = Field(min_length=1)
    ref_type: str | None = None
    ref_id: str | None = None


def build_body(request: LLMRequest, schema: type[BaseModel], settings: LLMSettings) -> JsonDict:
    """Keyword arguments of `chat.completions.create`, i.e. the JSON body of the request."""
    messages: list[JsonDict] = [m.model_dump() for m in request.messages]
    if settings.json_mode == "schema":
        response_format: JsonDict = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        }
    else:
        # First, so the stable part of the prompt stays at the start (prompt caching, 07 §12.2).
        text = json.dumps(schema.model_json_schema(), ensure_ascii=False, sort_keys=True)
        messages.insert(0, {"role": "system", "content": SCHEMA_INSTRUCTION + text})
        response_format = {"type": "json_object"}
    body: JsonDict = {
        "model": settings.model,
        "messages": messages,
        "response_format": response_format,
    }
    if settings.temperature is not None:
        body["temperature"] = settings.temperature
    if settings.reasoning_effort is not None:
        body["reasoning_effort"] = settings.reasoning_effort
    return body


def input_hash(base_url: str, body: JsonDict) -> str:
    """SHA-256 of the endpoint and body as canonical JSON (sorted keys, no extra spaces)."""
    canonical = json.dumps(
        {"base_url": base_url.rstrip("/"), "body": body},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
