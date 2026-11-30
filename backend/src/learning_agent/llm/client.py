"""`LLMClient.structured`: one chat request, answered as JSON and validated against a schema.

Modes (config `llm.mode`, or the `mode` argument):
- live: call the provider;
- record: call the provider and store the raw answer in the replay store, valid or not;
- replay: answer from the replay store only. No OpenAI client is even built, so this mode cannot
  reach the network; a request that was never recorded raises ReplayMissing.

Every call, failed or not, is written to the call log (07 §12.2). The SDK retries 408/409/429/5xx
and connection errors `max_retries` times with backoff; what still fails becomes LLMUnavailable.
"""

import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol, Self, cast

import httpx2
import openai
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ValidationError

from learning_agent.config import DEFAULT_CONFIG, LLMSettings
from learning_agent.llm.errors import (
    LLMConfigError,
    LLMError,
    LLMOutputInvalid,
    LLMUnavailable,
    ReplayMissing,
)
from learning_agent.llm.replay import Recorded, ReplayStore
from learning_agent.llm.request import JsonDict, LLMRequest, build_body, input_hash

type Mode = Literal["live", "record", "replay"]

API_KEY_ENV = "LLM_API_KEY"
BACKEND_DIR = DEFAULT_CONFIG.parents[1]  # relative `replay_dir` is resolved against backend/
MAX_ERROR_CHARS = 500


@dataclass(frozen=True)
class StructuredResult[T: BaseModel]:
    value: T
    input_hash: str
    model: str  # as reported by the provider (or by the fixture in replay mode)
    mode: Mode
    tokens_in: int | None
    tokens_out: int | None
    latency_ms: int


@dataclass(frozen=True)
class CallRecord:
    """One row of `llm_call_log` (07 §7)."""

    ts: datetime
    call_site: str
    prompt_version: str
    model: str
    input_hash: str
    mode: Mode
    tokens_in: int | None
    tokens_out: int | None
    latency_ms: int
    ok: bool
    error: str | None
    ref_type: str | None
    ref_id: str | None


class CallLog(Protocol):
    def write(self, record: CallRecord) -> None: ...


@dataclass
class MemoryCallLog:
    """Keeps the records in a list (tests, and runs without a database)."""

    records: list[CallRecord] = field(default_factory=lambda: [])

    def write(self, record: CallRecord) -> None:
        self.records.append(record)


@dataclass(frozen=True)
class _Answer:
    content: str
    model: str
    tokens_in: int | None
    tokens_out: int | None


class LLMClient:
    def __init__(
        self,
        settings: LLMSettings,
        *,
        api_key: str | None,
        call_log: CallLog,
        mode: Mode | None = None,
        http_client: httpx2.Client | None = None,  # tests pass a mock transport
    ) -> None:
        self.settings = settings
        self.mode: Mode = mode or settings.mode
        root = settings.replay_dir
        self.store = ReplayStore(root if root.is_absolute() else BACKEND_DIR / root)
        self._call_log = call_log
        self._openai: openai.OpenAI | None = None
        if self.mode != "replay":
            if not api_key:
                raise LLMConfigError(
                    f"{API_KEY_ENV} is not set, but mode={self.mode} calls the provider "
                    "(see backend/.env.example)"
                )
            self._openai = openai.OpenAI(
                api_key=api_key,
                base_url=settings.base_url,
                timeout=settings.timeout_s,
                max_retries=settings.max_retries,
                http_client=http_client,
            )

    @classmethod
    def from_env(
        cls, settings: LLMSettings, *, call_log: CallLog, mode: Mode | None = None
    ) -> Self:
        return cls(settings, api_key=os.environ.get(API_KEY_ENV), call_log=call_log, mode=mode)

    def structured[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> StructuredResult[T]:
        body = build_body(request, schema, self.settings)
        key = input_hash(self.settings.base_url, body)
        start = time.perf_counter()
        answer: _Answer | None = None
        try:
            answer = self._answer(request, body, key)
            value = _parse(answer.content, schema)
        except LLMError as exc:
            self._log(request, key, answer, start, error=exc)
            raise
        latency_ms = self._log(request, key, answer, start, error=None)
        return StructuredResult(
            value=value,
            input_hash=key,
            model=answer.model,
            mode=self.mode,
            tokens_in=answer.tokens_in,
            tokens_out=answer.tokens_out,
            latency_ms=latency_ms,
        )

    def _answer(self, request: LLMRequest, body: JsonDict, key: str) -> _Answer:
        if self._openai is None:  # replay
            recorded = self.store.load(request.call_site, key)
            if recorded is None:
                raise ReplayMissing(key, self.store.path(request.call_site, key))
            return _Answer(
                recorded.content, recorded.model, recorded.tokens_in, recorded.tokens_out
            )
        try:
            # `body` is a plain dict (it is also what gets hashed), so the SDK's overloads cannot
            # be resolved; without `stream` the result is a ChatCompletion.
            completion = cast(ChatCompletion, self._openai.chat.completions.create(**body))
        except openai.APIStatusError as exc:
            raise LLMUnavailable(f"HTTP {exc.status_code} from {self.settings.base_url}") from exc
        except openai.APITimeoutError as exc:  # reachable but slow (R7: reasoning models)
            raise LLMUnavailable(
                f"no answer from {self.settings.base_url} within {self.settings.timeout_s:g} s"
            ) from exc
        except openai.APIConnectionError as exc:
            raise LLMUnavailable(f"cannot reach {self.settings.base_url}: {exc}") from exc
        if not completion.choices:
            raise LLMOutputInvalid("the provider returned no choices")
        usage = completion.usage
        answer = _Answer(
            content=completion.choices[0].message.content or "",
            model=completion.model,
            tokens_in=usage.prompt_tokens if usage else None,
            tokens_out=_billed_output(
                usage.prompt_tokens, usage.completion_tokens, usage.total_tokens
            )
            if usage
            else None,
        )
        if self.mode == "record":  # before validation: a bad answer is replayed as bad
            self.store.save(
                Recorded(
                    input_hash=key,
                    call_site=request.call_site,
                    prompt_version=request.prompt_version,
                    model=answer.model,
                    recorded_at=datetime.now(UTC),
                    content=answer.content,
                    tokens_in=answer.tokens_in,
                    tokens_out=answer.tokens_out,
                )
            )
        return answer

    def _log(
        self,
        request: LLMRequest,
        key: str,
        answer: _Answer | None,
        start: float,
        *,
        error: LLMError | None,
    ) -> int:
        latency_ms = round((time.perf_counter() - start) * 1000)
        self._call_log.write(
            CallRecord(
                ts=datetime.now(UTC),
                call_site=request.call_site,
                prompt_version=request.prompt_version,
                model=answer.model if answer else self.settings.model,
                input_hash=key,
                mode=self.mode,
                tokens_in=answer.tokens_in if answer else None,
                tokens_out=answer.tokens_out if answer else None,
                latency_ms=latency_ms,
                ok=error is None,
                error=f"{type(error).__name__}: {error}"[:MAX_ERROR_CHARS] if error else None,
                ref_type=request.ref_type,
                ref_id=request.ref_id,
            )
        )
        return latency_ms


def _billed_output(prompt: int, completion: int, total: int) -> int:
    """Output tokens including hidden reasoning. OpenAI counts reasoning in completion_tokens;
    Gemini's compatible endpoint only in total_tokens (R7 smoke: 13 + 44 of 616)."""
    return max(completion, total - prompt)


def _parse[T: BaseModel](content: str, schema: type[T]) -> T:
    if not content.strip():
        raise LLMOutputInvalid("empty answer", raw=content)
    try:
        return schema.model_validate_json(content)
    except ValidationError as exc:
        raise LLMOutputInvalid(
            f"answer is not a valid {schema.__name__} ({exc.error_count()} error(s))", raw=content
        ) from exc
