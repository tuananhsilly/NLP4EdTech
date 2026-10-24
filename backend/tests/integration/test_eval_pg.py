"""Evaluation code against a real Postgres with HashEmbedder (skipped without a database)."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from learning_agent.config import DEFAULT_CONFIG, load_settings
from learning_agent.db import connect
from learning_agent.db.migrate import migrate
from learning_agent.domain import load_glossary, load_skills
from learning_agent.eval import candidates
from learning_agent.eval import retrieval as runner
from learning_agent.eval.candidates import candidate_ids
from learning_agent.eval.configs import CONFIGS
from learning_agent.eval.gold import GoldItem, GoldSet, OutOfScopeQuery, Queries
from learning_agent.eval.retrieval import (
    compare,
    evaluate,
    summarize,
    threshold_report,
    write_results,
)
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


# --- the evaluation runner ---------------------------------------------------------------


def mini_gold() -> GoldSet:
    # The English question is a chunk's own text, so R1 (dense, as is) ranks that chunk first.
    return GoldSet(
        version=1,
        source_commit=SOURCE.commit[:12],
        items=[
            GoldItem(
                id="q01",
                split="dev",
                skill="frac.mul",
                kind="procedure",
                queries=Queries(vi="Nhân hai phân số thế nào?", en=TEXT["m3:mul"]),
                relevant=("m3:mul",),
            ),
            GoldItem(
                id="q02",
                split="test",
                skill="frac.div",
                kind="definition",
                queries=Queries(vi="Số nghịch đảo là gì?", en=TEXT["m1:def"]),
                relevant=("m1:def", "m1:ex"),
            ),
        ],
        out_of_scope=[
            OutOfScopeQuery(id="o01", split="dev", kind="far", lang="en", query="Bake a cake"),
            OutOfScopeQuery(id="o02", split="test", kind="far", lang="vi", query="Trời mưa?"),
        ],
    )


def test_evaluate_ranks_each_item_in_both_languages(conn: store.Connection) -> None:
    records = evaluate(
        conn, EMBEDDER, GLOSSARY, SKILLS, SETTINGS, mini_gold(), [CONFIGS["R1"]], split="all"
    )
    assert [(r.config, r.item, r.lang) for r in records] == [
        ("R1", "q01", "vi"),
        ("R1", "q01", "en"),
        ("R1", "q02", "vi"),
        ("R1", "q02", "en"),
    ]
    en = next(r for r in records if (r.item, r.lang) == ("q02", "en"))
    assert en.ranked[0] == "m1:def"
    assert en.relevant_ranks["m1:def"] == 1
    assert (en.hit1, en.rr) == (1.0, 1.0)
    assert en.recall20 == 1.0  # both labels within the 5 chunks of the fixture
    assert en.top_cosine == pytest.approx(1.0, abs=1e-5)
    assert len(en.ranked) == len(CHUNKS)  # the cutoff (20) exceeds the fixture


def test_split_selects_items(conn: store.Connection) -> None:
    records = evaluate(
        conn, EMBEDDER, GLOSSARY, SKILLS, SETTINGS, mini_gold(), [CONFIGS["R1"]], split="test"
    )
    assert {r.item for r in records} == {"q02"}


def test_summary_and_results_file(conn: store.Connection, tmp_path: Path) -> None:
    gold = mini_gold()
    configs = [CONFIGS["R1"], CONFIGS["R2p"]]
    records = evaluate(conn, EMBEDDER, GLOSSARY, SKILLS, SETTINGS, gold, configs, split="all")
    summary = summarize(records, resamples=200, seed=0)
    r1_en = next(row for row in summary if (row.config, row.lang) == ("R1", "en"))
    assert r1_en.n_items == 2
    assert r1_en.metrics["hit1"].mean == 1.0
    assert {row.lang for row in summary} == {"vi", "en", "all"}
    diffs = compare(records, [("R2p", "R1")], resamples=200, seed=0)
    assert {d.label for d in diffs} >= {"R2p - R1 (all)", "R1 vi - en"}
    tau = threshold_report(conn, EMBEDDER, GLOSSARY, SKILLS, SETTINGS, gold)
    assert tau.dev_in_scope and tau.dev_out_of_scope and tau.test_in_scope and tau.test_out_of_scope

    path = write_results(tmp_path, {"git_commit": "abc", "seed": 0}, records, summary, diffs, tau)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0] == {"type": "meta", "git_commit": "abc", "seed": 0}
    assert sum(line["type"] == "query" for line in lines) == len(records)
    assert {"summary", "comparison", "tau"} <= {line["type"] for line in lines}


def test_a_bad_gold_set_stops_before_the_model_is_loaded(
    database_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def no_model(*args: object) -> None:
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(runner, "SentenceTransformerEmbedder", no_model)
    monkeypatch.setenv("DATABASE_URL", database_url)
    bad = mini_gold().model_dump(mode="json")
    bad["items"][0]["relevant"] = ["m9:gone"]
    path = tmp_path / "gold.yaml"
    path.write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
    assert runner.main(["--gold", str(path), "--out", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "q01: chunk m9:gone is not in the KB" in err
