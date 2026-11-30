"""chat.answer with a fake provider (httpx2.MockTransport) and hand-made search results."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest

from learning_agent.chat.answer import (
    FALLBACK,
    INVALID_QUESTION,
    NOT_IN_SOURCES,
    OUT_OF_SCOPE,
    READ_MORE,
    Answer,
    answer,
    answer_from_result,
)
from learning_agent.config import DEFAULT_CONFIG, Settings, load_settings
from learning_agent.domain import Glossary, SkillGraph
from learning_agent.kb import store
from learning_agent.kb.embedder import Embedder
from learning_agent.kb.query import PreparedQuery
from learning_agent.kb.retrieval import Hit, SearchResult
from learning_agent.llm.client import LLMClient, MemoryCallLog
from learning_agent.llm.prompts import load_prompt

QUESTION = "Chia hai phân số thế nào?"


class FakeProvider:
    def __init__(self, response: httpx2.Response) -> None:
        self.response = response
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.response

    def body(self) -> dict[str, Any]:
        return json.loads(self.requests[0].content)


def draft(text: str, *, answerable: bool = True) -> httpx2.Response:
    content = json.dumps({"answerable": answerable, "text_vi": text}, ensure_ascii=False)
    return httpx2.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gemini-reported",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {"prompt_tokens": 900, "completion_tokens": 80, "total_tokens": 980},
        },
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings(DEFAULT_CONFIG)
    llm = base.llm.model_copy(update={"replay_dir": tmp_path, "max_retries": 0})
    return base.model_copy(update={"llm": llm})


@pytest.fixture
def hits(make_hit: Callable[..., Hit]) -> list[Hit]:
    return [
        make_hit("m1:div", "Multiply by the reciprocal.", ["frac.div"], "Divide Fractions"),
        make_hit("m1:rec", "The reciprocal of a/b is b/a.", ["frac.div"], "Divide Fractions"),
        make_hit("m1:mul", "Multiply numerators.", ["frac.mul"], "Multiply Fractions"),
    ]


def result(hits: list[Hit], *, refused: bool = False) -> SearchResult:
    query = PreparedQuery(QUESTION, QUESTION, (), (), QUESTION, QUESTION)
    # search() empties hits when it refuses (R5-D7); they are kept here to show that a refusal
    # alone, whatever the hits, keeps the LLM out
    return SearchResult(query=query, hits=hits, top_cosine=0.7, tau=0.56, refused=refused)


def run(
    settings: Settings,
    glossary: Glossary,
    hits: list[Hit],
    provider: FakeProvider,
    *,
    refused: bool = False,
) -> Answer:
    llm = LLMClient(
        settings.llm,
        api_key="k",
        call_log=MemoryCallLog(),
        mode="live",
        http_client=httpx2.Client(transport=httpx2.MockTransport(provider)),
    )
    return answer_from_result(
        QUESTION,
        result(hits, refused=refused),
        glossary=glossary,
        llm=llm,
        prompt_version=settings.chat.prompt_version,
    )


def test_refused_retrieval_never_calls_the_llm(
    settings: Settings, glossary: Glossary, hits: list[Hit]
) -> None:
    provider = FakeProvider(draft("không dùng tới [1]."))
    got = run(settings, glossary, hits, provider, refused=True)
    assert (got.status, got.reason, got.text_vi) == ("refused", "out_of_scope", OUT_OF_SCOPE)
    assert provider.requests == []
    assert got.input_hash is None and got.citations == [] and got.top_cosine == 0.7


def test_an_answer_maps_its_citations_to_chunks(
    settings: Settings, glossary: Glossary, hits: list[Hit]
) -> None:
    text = (
        "Muốn chia hai phân số, em nhân với số nghịch đảo của phân số thứ hai [1]. "
        "Số nghịch đảo của a/b là b/a [2][1]."
    )
    provider = FakeProvider(draft(text))
    got = run(settings, glossary, hits, provider)
    assert (got.status, got.reason, got.text_vi, got.flags) == ("answered", None, text, [])
    assert [(c.n, c.chunk_id) for c in got.citations] == [(1, "m1:div"), (2, "m1:rec")]
    assert got.citations[0].attribution == hits[0].attribution
    assert got.sources == hits and got.input_hash is not None

    body = provider.body()
    assert body["response_format"]["json_schema"]["name"] == "AnswerDraft"
    system, user = body["messages"]
    assert system == {"role": "system", "content": load_prompt("chat.answer", "v1")}
    assert '<source n="3" section="Multiply Fractions">' in user["content"]
    assert user["content"].rstrip().endswith(f"<question>\n{QUESTION}\n</question>")


def test_citations_outside_the_context_are_dropped_from_an_answer(
    settings: Settings, glossary: Glossary, hits: list[Hit]
) -> None:
    got = run(settings, glossary, hits, FakeProvider(draft("Em nhân với số nghịch đảo [1][7].")))
    assert got.status == "answered"
    assert got.text_vi == "Em nhân với số nghịch đảo [1]."
    assert [f.kind for f in got.flags] == ["invalid_citation"]


def test_the_llm_may_say_the_sources_do_not_answer(
    settings: Settings, glossary: Glossary, hits: list[Hit]
) -> None:
    got = run(settings, glossary, hits, FakeProvider(draft("Sách không nói.", answerable=False)))
    assert (got.status, got.reason) == ("refused", "not_in_sources")
    assert got.text_vi.startswith(NOT_IN_SOURCES)
    assert got.input_hash is not None


def test_a_failed_llm_call_falls_back_to_the_sections_found(
    settings: Settings, glossary: Glossary, hits: list[Hit]
) -> None:
    provider = FakeProvider(httpx2.Response(500, json={"error": {"message": "boom"}}))
    got = run(settings, glossary, hits, provider)
    assert (got.status, got.reason) == ("fallback", "llm_error")
    # sections listed once each, in rank order
    assert got.text_vi == "\n".join(
        [FALLBACK, READ_MORE, "- Divide Fractions", "- Multiply Fractions"]
    )
    assert got.sources == hits and got.citations == []


def test_wrong_arithmetic_replaces_the_whole_answer(
    settings: Settings, glossary: Glossary, hits: list[Hit]
) -> None:
    text = "Em cộng tử với tử, mẫu với mẫu: 1/2 + 1/3 = 2/5 [3]."
    got = run(settings, glossary, hits, FakeProvider(draft(text)))
    assert (got.status, got.reason) == ("fallback", "arithmetic")
    assert "2/5" not in got.text_vi and got.text_vi.startswith(FALLBACK)
    assert [(f.kind, f.detail) for f in got.flags] == [("arithmetic", "1/2 + 1/3 = 2/5")]
    assert got.citations == []


def test_an_answer_without_any_valid_citation_falls_back(
    settings: Settings, glossary: Glossary, hits: list[Hit]
) -> None:
    got = run(settings, glossary, hits, FakeProvider(draft("Em nhân với số nghịch đảo [9].")))
    assert (got.status, got.reason) == ("fallback", "no_citation")
    assert got.text_vi.startswith(FALLBACK)


@pytest.mark.parametrize("question", ["   ", "x" * 1001])
def test_invalid_questions_are_refused_before_retrieval(settings: Settings, question: str) -> None:
    # conn, embedder and llm are never touched: the question is rejected first
    got = answer(
        question,
        conn=cast(store.Connection, None),
        embedder=cast(Embedder, None),
        glossary=cast(Glossary, None),
        skills=cast(SkillGraph, None),
        settings=settings,
        llm=cast(LLMClient, None),
    )
    assert (got.status, got.reason, got.text_vi) == (
        "refused",
        "invalid_question",
        INVALID_QUESTION,
    )
