"""Fixtures shared by the unit tests: hits and a glossary, without database or model."""

from typing import Protocol

import pytest

from learning_agent.domain import Glossary, load_glossary, load_skills
from learning_agent.kb.retrieval import Hit
from learning_agent.kb.skill_map import DEFAULT_GLOSSARY, DEFAULT_SKILLS


class MakeHit(Protocol):
    def __call__(
        self, chunk_id: str, text: str, skills: list[str], section: str = "Section"
    ) -> Hit: ...


def _make_hit(chunk_id: str, text: str, skills: list[str], section: str = "Section") -> Hit:
    return Hit(
        chunk_id=chunk_id,
        text=text,
        section_title=section,
        doc_type="theory",
        skills=skills,
        source_title="Prealgebra 2e",
        license="CC BY-NC-SA 4.0",
        attribution="OpenStax Prealgebra 2e, CC BY-NC-SA 4.0",
        rrf_score=0.03,
        dense_rank=1,
        dense_cosine=0.7,
        lexical_rank=1,
        lexical_score=0.1,
    )


@pytest.fixture(scope="session")
def make_hit() -> MakeHit:
    return _make_hit


@pytest.fixture(scope="session")
def glossary() -> Glossary:
    return load_glossary(DEFAULT_GLOSSARY, load_skills(DEFAULT_SKILLS))
