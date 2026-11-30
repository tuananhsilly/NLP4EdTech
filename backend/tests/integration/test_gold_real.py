"""The committed retrieval gold set against the real KB (skipped when the database is down)."""

import psycopg
import pytest

from learning_agent.db import connect
from learning_agent.domain import load_glossary, load_skills
from learning_agent.eval.gold import check_gold, load_gold
from learning_agent.kb.chunk import DEFAULT_MANIFEST
from learning_agent.kb.manifest import load_manifest
from learning_agent.kb.skill_map import DEFAULT_GLOSSARY, DEFAULT_SKILLS

GOLD = load_gold()

# Questions already used to pick the provisional tau in R5 (milestone, "Kiểm chứng"):
# they must not be in the test split (R6-D5).
R5_PROBES = {
    "Số nghịch đảo của phân số là gì?",
    "Mẫu số chung nhỏ nhất là gì?",
    "Làm thế nào để cộng hai phân số có mẫu số khác nhau?",
    "Làm sao rút gọn phân số?",
    "How do I convert a mixed number to an improper fraction?",
    "Thủ đô của Pháp là gì?",
    "What is the weather today?",
    "Who won the World Cup in 2022?",
    "Diện tích hình tròn tính thế nào?",
    "Số âm cộng số âm ra số gì?",
    "What is the reciprocal of a fraction?",  # the English smoke check of R5
}


def _existing_chunk_ids() -> set[str]:
    try:
        conn = connect()
    except (RuntimeError, psycopg.OperationalError) as e:
        pytest.skip(f"Postgres is not reachable ({e}); run `docker compose up -d`")
    with conn:
        try:
            rows = conn.execute("SELECT id FROM chunk").fetchall()
        except psycopg.errors.UndefinedTable:
            pytest.skip("the KB is not ingested (run kb.ingest)")
    if not rows:
        pytest.skip("the KB is empty (run kb.ingest)")
    return {str(chunk_id) for (chunk_id,) in rows}


def test_gold_set_passes_every_check_on_the_real_kb() -> None:
    skills = load_skills(DEFAULT_SKILLS)
    errors = check_gold(
        GOLD,
        skills=skills,
        glossary=load_glossary(DEFAULT_GLOSSARY, skills),
        source_commit=load_manifest(DEFAULT_MANIFEST).sources[0].commit,
        existing_ids=_existing_chunk_ids(),
    )
    assert errors == []


def test_r5_probes_stay_out_of_the_test_split() -> None:
    test_questions = {
        q for it in GOLD.items if it.split == "test" for q in (it.queries.vi, it.queries.en)
    }
    test_questions |= {o.query for o in GOLD.out_of_scope if o.split == "test"}
    assert test_questions.isdisjoint(R5_PROBES)


def test_every_skill_is_covered() -> None:
    assert {it.skill for it in GOLD.items} == set(load_skills(DEFAULT_SKILLS).topo_order())
