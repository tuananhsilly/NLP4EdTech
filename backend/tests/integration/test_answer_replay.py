"""chat.answer end to end on the real KB and model, with recorded Gemini answers (R8).

The LLM runs in replay mode: answers come from tests/fixtures/llm_replay/chat.answer/, recorded
with `python -m learning_agent.chat.ask ... --record`; no request leaves the machine. Skipped
when the database is down, the KB is not ingested or the model is not cached.

The fixture key is the hash of the whole request, so changing the prompt, the retrieval
settings or the KB changes it: the test then fails and shows the ReplayMissing error (it is not
skipped), and the answers must be recorded again.
"""

from collections.abc import Callable, Iterator

import psycopg
import pytest

from learning_agent.chat.answer import Answer, answer
from learning_agent.config import DEFAULT_CONFIG, Settings, load_settings
from learning_agent.db import connect
from learning_agent.domain import load_glossary, load_skills
from learning_agent.kb import store
from learning_agent.kb.embedder import SentenceTransformerEmbedder
from learning_agent.kb.skill_map import DEFAULT_GLOSSARY, DEFAULT_SKILLS
from learning_agent.llm.client import LLMClient, MemoryCallLog

SETTINGS: Settings = load_settings(DEFAULT_CONFIG)
SKILLS = load_skills(DEFAULT_SKILLS)
GLOSSARY = load_glossary(DEFAULT_GLOSSARY, SKILLS)


def _model_is_cached() -> bool:  # same check as tests/unit/kb/test_embedder.py
    from huggingface_hub import try_to_load_from_cache

    s = SETTINGS.embedding
    return isinstance(try_to_load_from_cache(s.model_id, "config.json", revision=s.revision), str)


pytestmark = pytest.mark.skipif(
    not _model_is_cached(), reason="model not downloaded (run kb.ingest once)"
)


@pytest.fixture(scope="module")
def conn() -> Iterator[store.Connection]:
    try:
        c = connect()
    except (RuntimeError, psycopg.OperationalError) as e:
        pytest.skip(f"Postgres is not reachable ({e}); run `docker compose up -d`")
    with c:
        try:
            embedded = c.execute("SELECT count(embedding) FROM chunk").fetchone()
        except psycopg.errors.UndefinedTable:
            pytest.skip("the KB is not ingested (run kb.ingest)")
        if embedded is None or embedded[0] == 0:
            pytest.skip("the KB has no embeddings (run kb.ingest)")
        yield c


@pytest.fixture(scope="module")
def ask(conn: store.Connection) -> Iterator[tuple[MemoryCallLog, Callable[[str], Answer]]]:
    embedder = SentenceTransformerEmbedder(SETTINGS.embedding)
    log = MemoryCallLog()
    llm = LLMClient(SETTINGS.llm, api_key=None, call_log=log, mode="replay")

    def run(question: str) -> Answer:
        return answer(
            question,
            conn=conn,
            embedder=embedder,
            glossary=GLOSSARY,
            skills=SKILLS,
            settings=SETTINGS,
            llm=llm,
        )

    yield log, run


@pytest.mark.parametrize(
    ("question", "must_cite"),
    [
        ("Làm sao rút gọn phân số?", {"m81286:fs-id1578323", "m81286:eip-758"}),
        ("Số nghịch đảo của phân số là gì?", {"m81286:fs-id2946118"}),  # R4's failure case
    ],
)
def test_recorded_answers_cite_the_right_chunks(
    ask: tuple[MemoryCallLog, Callable[[str], Answer]], question: str, must_cite: set[str]
) -> None:
    log, run = ask
    got = run(question)
    if got.reason == "llm_error":  # answer() turns ReplayMissing into a fallback: show why
        pytest.fail(f"no recorded answer: {log.records[-1].error}")
    assert (got.status, got.reason) == ("answered", None)
    cited = {c.chunk_id for c in got.citations}
    assert cited & must_cite, f"expected one of {must_cite}, got {cited}"
    assert all(f.kind != "arithmetic" for f in got.flags)
    assert "Prealgebra 2e" in got.citations[0].attribution
    assert log.records[-1].mode == "replay" and log.records[-1].ok


def test_out_of_scope_questions_are_refused_without_the_llm(
    ask: tuple[MemoryCallLog, Callable[[str], Answer]],
) -> None:
    log, run = ask
    calls = len(log.records)
    got = run("Thủ đô của Pháp là gì?")
    assert (got.status, got.reason) == ("refused", "out_of_scope")
    assert len(log.records) == calls
