"""`chat.answer` (R8): a Vietnamese answer with [n] citations, or a refusal, or a safe fallback.

    question → search (R5) → refused? fixed refusal, no LLM call
             → numbered context → LLM (prompt chat.answer/<version>, schema AnswerDraft)
             → checks: citations, arithmetic, terminology, markup

Problems with the question or the LLM never escape as exceptions: they become `status` and
`reason`, so the API (R9) only displays the result and every failure can be counted. A wrong
calculation or an answer without any valid citation is replaced by a fallback that lists the
textbook sections found (07 §11, §15.1). Database and model errors still propagate.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from learning_agent.chat.checks import Flag, check_answer
from learning_agent.chat.context import build_context
from learning_agent.config import Settings
from learning_agent.domain import Glossary, SkillGraph
from learning_agent.kb import store
from learning_agent.kb.embedder import Embedder
from learning_agent.kb.retrieval import Hit, SearchResult, search
from learning_agent.llm.client import LLMClient
from learning_agent.llm.errors import LLMError
from learning_agent.llm.prompts import load_prompt
from learning_agent.llm.request import LLMRequest, Message

CALL_SITE = "chat.answer"

type Status = Literal["answered", "refused", "fallback"]
type Reason = Literal[
    "invalid_question", "out_of_scope", "not_in_sources", "llm_error", "arithmetic", "no_citation"
]

INVALID_QUESTION = "Em hãy viết một câu hỏi ngắn gọn về phân số nhé."
OUT_OF_SCOPE = "Mình chưa có tài liệu về câu này. Em thử hỏi về phân số nhé!"
NOT_IN_SOURCES = "Các đoạn sách mình tìm được chưa trả lời được câu này."
FALLBACK = "Mình chưa trả lời được câu này một cách chắc chắn."
READ_MORE = "Em có thể đọc các mục sau trong sách:"


class AnswerDraft(BaseModel):
    """What the LLM returns. Citations are the [n] markers in the text, not a separate field,
    so the text and the list of citations cannot disagree."""

    model_config = ConfigDict(extra="forbid")

    answerable: bool
    text_vi: str


@dataclass(frozen=True)
class Citation:
    n: int
    chunk_id: str
    section_title: str
    source_title: str
    attribution: str
    license: str


@dataclass(frozen=True)
class Answer:
    status: Status
    reason: Reason | None  # None when answered
    text_vi: str
    citations: list[Citation]  # in order of first appearance in text_vi
    sources: list[Hit]  # the context given to the LLM ([n] is sources[n - 1])
    flags: list[Flag]
    top_cosine: float | None
    prompt_version: str
    input_hash: str | None  # of the LLM call, when it returned


def _with_sections(message: str, hits: list[Hit]) -> str:
    sections = list(dict.fromkeys(hit.section_title for hit in hits))
    return "\n".join([message, READ_MORE, *(f"- {s}" for s in sections)])


def answer_from_result(
    question: str,
    result: SearchResult,
    *,
    glossary: Glossary,
    llm: LLMClient,
    prompt_version: str,
) -> Answer:
    def finish(
        status: Status,
        reason: Reason | None,
        text: str,
        *,
        citations: list[Citation] | None = None,
        flags: list[Flag] | None = None,
        input_hash: str | None = None,
    ) -> Answer:
        return Answer(
            status=status,
            reason=reason,
            text_vi=text,
            citations=citations or [],
            sources=result.hits,
            flags=flags or [],
            top_cosine=result.top_cosine,
            prompt_version=prompt_version,
            input_hash=input_hash,
        )

    hits = result.hits
    if result.refused or not hits:
        return finish("refused", "out_of_scope", OUT_OF_SCOPE)

    context = build_context(question, hits, glossary)
    request = LLMRequest(
        call_site=CALL_SITE,
        prompt_version=prompt_version,
        messages=(
            Message(role="system", content=load_prompt(CALL_SITE, prompt_version)),
            Message(role="user", content=context.user_message),
        ),
    )
    try:
        generated = llm.structured(request, AnswerDraft)
    except LLMError:
        return finish("fallback", "llm_error", _with_sections(FALLBACK, hits))
    key = generated.input_hash
    if not generated.value.answerable:
        return finish(
            "refused", "not_in_sources", _with_sections(NOT_IN_SOURCES, hits), input_hash=key
        )

    checked = check_answer(generated.value.text_vi, n_sources=len(hits), glossary=glossary)
    if any(f.kind == "arithmetic" for f in checked.flags):
        return finish(
            "fallback",
            "arithmetic",
            _with_sections(FALLBACK, hits),
            flags=checked.flags,
            input_hash=key,
        )
    if not checked.cited:
        return finish(
            "fallback",
            "no_citation",
            _with_sections(FALLBACK, hits),
            flags=checked.flags,
            input_hash=key,
        )
    citations = [
        Citation(
            n=n,
            chunk_id=hits[n - 1].chunk_id,
            section_title=hits[n - 1].section_title,
            source_title=hits[n - 1].source_title,
            attribution=hits[n - 1].attribution,
            license=hits[n - 1].license,
        )
        for n in checked.cited
    ]
    return finish(
        "answered", None, checked.text, citations=citations, flags=checked.flags, input_hash=key
    )


def answer(
    question: str,
    *,
    conn: store.Connection,
    embedder: Embedder,
    glossary: Glossary,
    skills: SkillGraph,
    settings: Settings,
    llm: LLMClient,
) -> Answer:
    question = question.strip()
    if not question or len(question) > settings.retrieval.max_query_chars:
        return Answer(
            status="refused",
            reason="invalid_question",
            text_vi=INVALID_QUESTION,
            citations=[],
            sources=[],
            flags=[],
            top_cosine=None,
            prompt_version=settings.chat.prompt_version,
            input_hash=None,
        )
    result = search(conn, embedder, glossary, skills, settings.retrieval, question)
    return answer_from_result(
        question, result, glossary=glossary, llm=llm, prompt_version=settings.chat.prompt_version
    )
