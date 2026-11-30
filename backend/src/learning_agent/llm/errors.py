"""Errors of the LLM adapter. Callers catch `LLMError` and fall back (07 §12.1, §14)."""

from pathlib import Path


class LLMError(Exception):
    """Base class: no usable structured answer was obtained."""


class LLMConfigError(LLMError):
    """The client cannot be built as configured (for example LLM_API_KEY is missing)."""


class LLMUnavailable(LLMError):
    """The provider could not be reached or refused the request (after the SDK's retries)."""


class LLMOutputInvalid(LLMError):
    """The answer is empty, not JSON, or does not match the schema; `raw` keeps the text."""

    def __init__(self, message: str, *, raw: str | None = None) -> None:
        super().__init__(message)
        self.raw = raw


class ReplayMissing(LLMError):
    """Replay mode found no recorded response for this request (it never calls the network)."""

    def __init__(self, input_hash: str, path: Path) -> None:
        super().__init__(
            f"no recorded response for input hash {input_hash} (expected {path}); "
            "record it once with mode=record"
        )
        self.input_hash = input_hash
        self.path = path
