"""The retrieval gold set (R6): eval/datasets/retrieval_gold.yaml.

Each item is one question asked in Vietnamese and in English (R6-D1), labelled with the set of
chunks that answer it (binary labels, R6-D7). Out-of-scope questions only serve the threshold.
The file stores chunk ids, never chunk text (the source is CC BY-NC-SA, R6-D6).

`load_gold` checks the shape; `check_gold` checks everything else and returns every problem at
once, so that a hand-written file is fixed in one pass. A draft without labels loads, so that
the labelling tool (eval/candidates.py) can read it, but does not pass the check.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from learning_agent.domain import Glossary, SkillGraph
from learning_agent.domain._loading import load_yaml_model
from learning_agent.kb.chunk import REPO_ROOT

DEFAULT_GOLD = REPO_ROOT / "eval" / "datasets" / "retrieval_gold.yaml"
EXPECTED_ITEMS: Mapping[str, int] = {"dev": 5, "test": 10}  # R6-D1, R6-D5

Split = Literal["dev", "test"]
Lang = Literal["vi", "en"]


class Queries(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    vi: str = Field(min_length=1)
    en: str = Field(min_length=1)


class GoldItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^q\d{2}$")
    split: Split
    skill: str
    kind: Literal["definition", "procedure", "concept", "example"]
    queries: Queries
    relevant: tuple[str, ...] = ()
    note: str | None = None


class OutOfScopeQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^o\d{2}$")
    split: Split
    kind: Literal["far", "near"]  # near: mathematics outside the KB (e.g. negative numbers)
    lang: Lang
    query: str = Field(min_length=1)


class GoldSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1]
    source_commit: str = Field(pattern=r"^[0-9a-f]{7,40}$")  # chunk ids hold for this commit
    items: list[GoldItem]
    out_of_scope: list[OutOfScopeQuery]


def load_gold(path: Path = DEFAULT_GOLD) -> GoldSet:
    return load_yaml_model(path, GoldSet)


def check_gold(
    gold: GoldSet,
    *,
    skills: SkillGraph,
    glossary: Glossary,
    source_commit: str,
    existing_ids: set[str],
    expected_items: Mapping[str, int] = EXPECTED_ITEMS,
) -> list[str]:
    """Every problem of `gold`, as messages (empty: the gold set is usable).

    `source_commit` is the manifest's pinned commit; `existing_ids` the chunk ids in the KB.
    """
    errors: list[str] = []
    if not source_commit.startswith(gold.source_commit):
        errors.append(
            f"source_commit {gold.source_commit} does not match the manifest commit "
            f"{source_commit[:12]}"
        )

    seen_ids: set[str] = set()
    seen_questions: dict[str, str] = {}

    def question(owner: str, text: str, lang: Lang) -> None:
        key = " ".join(text.casefold().split())
        if key in seen_questions:
            errors.append(f"{owner}: question also used by {seen_questions[key]}: {text!r}")
        else:
            seen_questions[key] = owner
        if lang == "vi":  # ADR-15: canonical terms only
            for phrase, _ in glossary.noncanonical_found(text):
                errors.append(f"{owner}: non-canonical Vietnamese {phrase!r}")
            for phrase, _ in glossary.forbidden_found(text):
                errors.append(f"{owner}: forbidden Vietnamese {phrase!r}")

    for entry in [*gold.items, *gold.out_of_scope]:
        if entry.id in seen_ids:
            errors.append(f"duplicate id: {entry.id}")
        seen_ids.add(entry.id)

    for it in gold.items:
        question(it.id, it.queries.vi, "vi")
        question(it.id, it.queries.en, "en")
        if it.skill not in skills:
            errors.append(f"{it.id}: unknown skill {it.skill}")
        if not it.relevant:
            errors.append(f"{it.id}: no relevant chunk")
        listed: set[str] = set()
        for chunk_id in it.relevant:
            if chunk_id in listed:
                errors.append(f"{it.id}: chunk {chunk_id} listed twice")
            listed.add(chunk_id)
            if chunk_id not in existing_ids:
                errors.append(f"{it.id}: chunk {chunk_id} is not in the KB")
    for oos in gold.out_of_scope:
        question(oos.id, oos.query, oos.lang)

    for split, expected in expected_items.items():
        n = sum(it.split == split for it in gold.items)
        if n != expected:
            errors.append(f"{n} items in {split}, expected {expected}")
        if not any(oos.split == split for oos in gold.out_of_scope):
            errors.append(f"no out-of-scope question in {split}")
    return errors
