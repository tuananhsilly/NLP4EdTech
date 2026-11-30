"""Recorded LLM responses, one JSON file per request: <root>/<call_site>/<input_hash>.json.

A fixture keeps the response only, never the request: prompts of `chat.answer` contain chunk
text (CC BY-NC-SA), which is not copied into the repository (R6-D6). `call_site` and
`prompt_version` say what the response answers.
"""

import re
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from learning_agent.llm.errors import LLMOutputInvalid
from learning_agent.llm.request import CALL_SITE_PATTERN

HASH_PATTERN = r"^[0-9a-f]{64}$"


class Recorded(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_hash: str = Field(pattern=HASH_PATTERN)
    call_site: str = Field(pattern=CALL_SITE_PATTERN)
    prompt_version: str
    model: str  # as reported by the provider
    recorded_at: datetime
    content: str  # the raw message text, validated against the schema again on every replay
    tokens_in: int | None
    tokens_out: int | None


class ReplayStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, call_site: str, input_hash: str) -> Path:
        # Both patterns rule out "/" and "..", so the path cannot leave the root.
        if re.fullmatch(CALL_SITE_PATTERN, call_site) is None:
            raise ValueError(f"malformed call site: {call_site!r}")
        if re.fullmatch(HASH_PATTERN, input_hash) is None:
            raise ValueError(f"malformed input hash: {input_hash!r}")
        return self.root / call_site / f"{input_hash}.json"

    def load(self, call_site: str, input_hash: str) -> Recorded | None:
        """The recorded response, or None if there is none. A broken file is an error."""
        path = self.path(call_site, input_hash)
        if not path.exists():
            return None
        try:
            recorded = Recorded.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise LLMOutputInvalid(f"{path}: unreadable replay fixture: {exc}") from exc
        if (recorded.call_site, recorded.input_hash) != (call_site, input_hash):
            raise LLMOutputInvalid(f"{path}: fixture belongs to another request")
        return recorded

    def save(self, recorded: Recorded) -> Path:
        path = self.path(recorded.call_site, recorded.input_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(recorded.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path
