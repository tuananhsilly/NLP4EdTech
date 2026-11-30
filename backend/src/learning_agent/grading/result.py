"""Grade result shared by all activity types (07 §7.2, ADR-14 §3)."""

from pydantic import BaseModel, ConfigDict


class GradeResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    correct: bool
    normalized_answer: str | None
    # a list, because two misconception rules may produce the same answer (collision)
    matched_misconceptions: list[str] = []
    step_index_failed: int | None = None
    parse_error: str | None = None
