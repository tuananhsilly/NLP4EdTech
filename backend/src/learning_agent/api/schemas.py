"""What the API sends and receives. The frontend's TypeScript types are generated from these
models through OpenAPI (07 §13), so each shape is defined once, here.

`AskResponse` is the public view of `chat.answer.Answer`: it leaves out the retrieval internals
of `Hit` (ranks and scores of each branch) and the LLM input hash.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from learning_agent.chat.answer import Answer, Reason, Status
from learning_agent.chat.checks import FlagKind


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Length is checked by chat.answer against retrieval.max_query_chars (one limit, in config)
    question: str


class ResponseRequest(BaseModel):
    """A student's answer to the open activity of a learning session (M4)."""

    model_config = ConfigDict(extra="forbid")

    activity_id: str = Field(min_length=1, max_length=100)
    # an option id, a typed number or a shaded count; a list for ordering and step by step
    answer: (
        Annotated[str, Field(max_length=50)]
        | Annotated[list[Annotated[str, Field(max_length=50)]], Field(max_length=6)]
    )


class StartRequest(BaseModel):
    """Start a learning session, from the whole path or from one skill (M5)."""

    model_config = ConfigDict(extra="forbid")

    skill_id: str | None = None


class SourceOut(BaseModel):
    n: int  # cited as [n] in text_vi
    chunk_id: str
    section_title: str
    text: str  # the English passage, always shown with its attribution (CC BY-NC-SA)
    attribution: str
    license: str


class FlagOut(BaseModel):
    kind: FlagKind
    detail: str


class AskResponse(BaseModel):
    status: Status
    reason: Reason | None  # None when answered
    text_vi: str
    cited: list[int]  # the n cited in text_vi, in order of first appearance
    sources: list[SourceOut]  # the context given to the LLM; [n] is sources[n - 1]
    flags: list[FlagOut]
    top_cosine: float | None
    prompt_version: str
    latency_ms: int


class Health(BaseModel):
    db: bool


def to_response(answer: Answer, latency_ms: int) -> AskResponse:
    return AskResponse(
        status=answer.status,
        reason=answer.reason,
        text_vi=answer.text_vi,
        cited=[c.n for c in answer.citations],
        sources=[
            SourceOut(
                n=n,
                chunk_id=hit.chunk_id,
                section_title=hit.section_title,
                text=hit.text,
                attribution=hit.attribution,
                license=hit.license,
            )
            for n, hit in enumerate(answer.sources, start=1)
        ],
        flags=[FlagOut(kind=f.kind, detail=f.detail) for f in answer.flags],
        top_cosine=answer.top_cosine,
        prompt_version=answer.prompt_version,
        latency_ms=latency_ms,
    )
