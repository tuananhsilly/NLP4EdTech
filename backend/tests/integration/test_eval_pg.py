"""Evaluation code against a real Postgres with HashEmbedder (skipped without a database)."""

from collections.abc import Iterator

import pytest

from learning_agent.config import DEFAULT_CONFIG, load_settings
from learning_agent.db import connect
from learning_agent.db.migrate import migrate
from learning_agent.domain import load_glossary, load_skills
from learning_agent.eval import candidates
from learning_agent.eval.candidates import candidate_ids
from learning_agent.eval.gold import GoldItem, Queries
from learning_agent.kb import store
from learning_agent.kb.chunk import DEFAULT_MANIFEST
from learning_agent.kb.chunker import Chunk, DocType
from learning_agent.kb.embedder import HashEmbedder
from learning_agent.kb.manifest import load_manifest
from learning_agent.kb.query import prepare_query
from learning_agent.kb.retrieval import SearchResult
from learning_agent.kb.skill_map import DEFAULT_GLOSSARY, DEFAULT_SKILLS

SOURCE = load_manifest(DEFAULT_MANIFEST).sources[0]
SKILLS = load_skills(DEFAULT_SKILLS)
GLOSSARY = load_glossary(DEFAULT_GLOSSARY, SKILLS)
SETTINGS = load_settings(DEFAULT_CONFIG).retrieval
EMBEDDER = HashEmbedder(dim=1024)


def chunk(id_: str, doc_type: DocType, text: str) -> Chunk:
    return Chunk(
        id=id_,
        module_id=id_.split(":")[0],
        section_title="S",
        doc_type=doc_type,
        text=text,
        in_scope=True,
        scope_reason=None,
    )


CHUNKS = [
    chunk("m1:def", "definition", "The reciprocal of a fraction is found by inverting it."),
    chunk("m1:ex", "worked_example", "Divide 1/2 by 3/4 using the reciprocal."),
    chunk("m2:lcd", "worked_example", "Find the LCD of 1/4 and 1/6."),
    chunk("m2:add", "theory", "Add fractions with a common denominator."),
    chunk("m3:mul", "theory", "Multiply the numerators and multiply the denominators."),
]
CHUNK_SKILLS = {
    "m1:def": ("frac.div",),
    "m1:ex": ("frac.div",),
    "m2:lcd": ("frac.common_den",),
    "m2:add": ("frac.add_sub.like_den",),
    "m3:mul": ("frac.mul",),
}
TEXT = {c.id: c.text for c in CHUNKS}


@pytest.fixture(scope="module")
def conn(database_url: str) -> Iterator[store.Connection]:
    with connect(database_url) as c:
        migrate(c)
        vectors = {c.id: EMBEDDER.embed_query(c.text) for c in CHUNKS}
        store.load(c, SOURCE, SKILLS, CHUNKS, CHUNK_SKILLS, vectors)
        yield c


def test_candidate_pool_joins_retrieval_hits_and_the_chunks_of_the_skill(
    conn: store.Connection,
) -> None:
    item = GoldItem(
        id="q01",
        split="dev",
        skill="frac.div",
        kind="concept",
        queries=Queries(vi="Phép nhân phân số là gì?", en=TEXT["m3:mul"]),
    )
    pool = candidate_ids(conn, EMBEDDER, GLOSSARY, SKILLS, SETTINGS, item, depth=1)
    assert {"m1:def", "m1:ex"} <= pool  # every chunk of the item's skill
    assert "m3:mul" in pool  # top hit of R1 for the English query (its own text)


def test_candidate_pool_keeps_skill_chunks_that_no_system_retrieves(
    conn: store.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With retrieval returning nothing, the pool is exactly the chunks of the item's skill:
    # chunks every system misses can still be labelled (R6-D2).
    def no_hits(*args: object, **kwargs: object) -> SearchResult:
        query = prepare_query("x", GLOSSARY, dense_mode="a", max_chars=10)
        return SearchResult(query, [], top_cosine=None, tau=0.5, refused=False)

    monkeypatch.setattr(candidates, "run_config", no_hits)
    item = GoldItem(
        id="q02",
        split="dev",
        skill="frac.common_den",
        kind="concept",
        queries=Queries(vi="Mẫu số chung là gì?", en="What is a common denominator?"),
    )
    assert candidate_ids(conn, EMBEDDER, GLOSSARY, SKILLS, SETTINGS, item) == {"m2:lcd"}
