"""Chunking the real Prealgebra modules (needs scripts/fetch_sources.sh; skipped otherwise)."""

from pathlib import Path

import pytest

from learning_agent.config import load_settings
from learning_agent.domain import load_skills
from learning_agent.kb.chunk import (
    DEFAULT_MANIFEST,
    DEFAULT_SOURCES,
    build_chunks,
    source_dir,
    write_jsonl,
)
from learning_agent.kb.chunker import Chunk
from learning_agent.kb.manifest import load_manifest
from learning_agent.kb.skill_map import (
    DEFAULT_SKILL_MAP,
    DEFAULT_SKILLS,
    assign_skills,
    load_skill_map,
)

MANIFEST = load_manifest(DEFAULT_MANIFEST)

pytestmark = pytest.mark.skipif(
    not source_dir(MANIFEST, DEFAULT_SOURCES).exists(),
    reason="raw sources not fetched (scripts/fetch_sources.sh)",
)


MAX_WORDS = load_settings().chunking.max_words


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    return build_chunks(MANIFEST, DEFAULT_SOURCES, max_words=MAX_WORDS)


def test_ids_are_unique_and_belong_to_manifest_modules(chunks: list[Chunk]) -> None:
    module_ids = {m.id for m in MANIFEST.sources[0].modules}
    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.module_id for c in chunks} <= module_ids
    assert all(c.id.startswith(c.module_id + ":") for c in chunks)


def test_no_xml_left_in_text(chunks: list[Chunk]) -> None:
    assert [c.id for c in chunks if "</" in c.text or "<m:" in c.text] == []


def test_counts_match_the_milestone_record(chunks: list[Chunk]) -> None:
    # M6a R2 + R3-D1: 249 chunks, 139 in scope. A change here changes the KB: update the record
    assert (len(chunks), sum(c.in_scope for c in chunks)) == (249, 139)


def test_build_is_deterministic(chunks: list[Chunk]) -> None:
    assert build_chunks(MANIFEST, DEFAULT_SOURCES, max_words=MAX_WORDS) == chunks


def test_known_worked_example_is_rendered_and_in_scope(chunks: list[Chunk]) -> None:
    example = next(c for c in chunks if c.id == "m81289:fs-id1858347")
    assert example.doc_type == "worked_example"
    assert example.in_scope
    assert example.text.startswith("Example: Find the LCD for the fractions 7/12 and 5/18.")


def test_module_marked_out_is_entirely_out_of_scope(chunks: list[Chunk]) -> None:
    solve_equations = [c for c in chunks if c.module_id == "m81291"]
    assert solve_equations
    assert all(c.scope_reason == "module_out" for c in solve_equations)


@pytest.mark.parametrize(
    "chunk_id",
    [
        "m81287:fs-id4224324",  # complex fraction
        "m81298:fs-id1883068",  # circumference of a circle
        "m81298:fs-id2817472",  # diameter of a circle
        "m81298:fs-id3230973",  # radius of a circle
        "m81298:fs-id1389226",  # Key Concepts, half of it about circles
    ],
)
def test_chunks_of_excluded_topics_outside_sections_are_out_of_scope(
    chunks: list[Chunk], chunk_id: str
) -> None:
    # R3-D1: glossary terms and Key Concepts sit outside the sections listed in exclude_sections
    chunk = next(c for c in chunks if c.id == chunk_id)
    assert chunk.scope_reason == "excluded_section"


def test_every_in_scope_chunk_has_a_skill_and_every_map_entry_is_used(
    chunks: list[Chunk],
) -> None:
    skill_map = load_skill_map(DEFAULT_SKILL_MAP, load_skills(DEFAULT_SKILLS))
    assigned = assign_skills(chunks, skill_map)  # raises on either problem
    assert set(assigned) == {c.id for c in chunks if c.in_scope}


def test_jsonl_round_trip(chunks: list[Chunk], tmp_path: Path) -> None:
    out = tmp_path / "chunks.jsonl"
    write_jsonl(chunks, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [Chunk.model_validate_json(line) for line in lines] == chunks
