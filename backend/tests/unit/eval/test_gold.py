from pathlib import Path
from typing import Any

import pytest
import yaml

from learning_agent.domain import CurriculumError, Glossary, GlossaryTerm, Skill, SkillGraph
from learning_agent.eval.gold import GoldSet, check_gold, load_gold

SKILLS = SkillGraph(
    [
        Skill(id="frac.concept", name_vi="x", name_en="x"),
        Skill(id="frac.div", name_vi="x", name_en="x", prerequisites=("frac.concept",)),
    ]
)
GLOSSARY = Glossary(
    [
        GlossaryTerm(
            en="least common denominator",
            vi="mẫu số chung nhỏ nhất",
            noncanonical_vi=("mẫu số chung bé nhất",),
        ),
        GlossaryTerm(en="reciprocal", vi="số nghịch đảo", forbidden_vi=("số đối",)),
    ]
)
COMMIT = "38cae454e644abf9f0a623e876994553881597c9"
EXISTING = {"m1:a", "m1:b", "m1:c"}
EXPECTED = {"dev": 1, "test": 2}


def item(id_: str, split: str, vi: str, en: str, relevant: list[str]) -> dict[str, Any]:
    return {
        "id": id_,
        "split": split,
        "skill": "frac.div",
        "kind": "definition",
        "queries": {"vi": vi, "en": en},
        "relevant": relevant,
    }


def valid() -> dict[str, Any]:
    return {
        "version": 1,
        "source_commit": "38cae454e644",
        "items": [
            item("q01", "dev", "Số nghịch đảo là gì?", "What is a reciprocal?", ["m1:a"]),
            item("q02", "test", "Chia phân số thế nào?", "How to divide?", ["m1:b", "m1:c"]),
            item("q03", "test", "Mẫu số chung nhỏ nhất?", "What is the LCD?", ["m1:c"]),
        ],
        "out_of_scope": [
            {"id": "o01", "split": "dev", "kind": "far", "lang": "vi", "query": "Thời tiết?"},
            {"id": "o02", "split": "test", "kind": "near", "lang": "en", "query": "Area?"},
        ],
    }


def check(data: dict[str, Any]) -> list[str]:
    return check_gold(
        GoldSet.model_validate(data),
        skills=SKILLS,
        glossary=GLOSSARY,
        source_commit=COMMIT,
        existing_ids=EXISTING,
        expected_items=EXPECTED,
    )


def test_a_valid_gold_set_has_no_errors() -> None:
    assert check(valid()) == []


def test_load_gold_reads_yaml(tmp_path: Path) -> None:
    path = tmp_path / "gold.yaml"
    path.write_text(yaml.safe_dump(valid(), allow_unicode=True), encoding="utf-8")
    gold = load_gold(path)
    assert [i.id for i in gold.items] == ["q01", "q02", "q03"]
    assert gold.items[1].relevant == ("m1:b", "m1:c")


@pytest.mark.parametrize(
    "broken",
    [
        {"items": [{**item("q01", "dev", "a", "b", []), "queries": {"vi": "a"}}]},  # no en
        {"items": [{**item("q01", "dev", "a", "b", []), "split": "train"}]},
        {"items": [{**item("q01", "dev", "a", "b", []), "kind": "story"}]},
        {"version": 2},
        {"extra": True},
    ],
)
def test_schema_violations_are_rejected(tmp_path: Path, broken: dict[str, Any]) -> None:
    path = tmp_path / "gold.yaml"
    path.write_text(yaml.safe_dump({**valid(), **broken}, allow_unicode=True), encoding="utf-8")
    with pytest.raises(CurriculumError):
        load_gold(path)


def test_a_draft_without_labels_loads_but_fails_the_check() -> None:
    data = valid()
    data["items"][0]["relevant"] = []
    assert check(data) == ["q01: no relevant chunk"]


def test_every_violation_is_reported_at_once() -> None:
    data = valid()
    data["items"][1]["id"] = "q01"  # duplicate id
    data["items"][2]["skill"] = "frac.unknown"
    data["items"][2]["relevant"] = ["m1:c", "m1:gone", "m1:c"]
    errors = check(data)
    assert "duplicate id: q01" in errors
    assert "q03: unknown skill frac.unknown" in errors
    assert "q03: chunk m1:gone is not in the KB" in errors
    assert "q03: chunk m1:c listed twice" in errors


def test_vietnamese_queries_must_use_canonical_terms() -> None:
    # ADR-15: the gold set uses canonical terms only, so its numbers are an upper bound.
    data = valid()
    data["items"][2]["queries"]["vi"] = "Tìm mẫu số chung bé nhất"
    data["out_of_scope"][0]["query"] = "Số đối của 3 là gì?"
    errors = check(data)
    assert "q03: non-canonical Vietnamese 'mẫu số chung bé nhất'" in errors
    assert "o01: forbidden Vietnamese 'số đối'" in errors


def test_the_same_question_cannot_appear_twice() -> None:
    data = valid()
    data["items"][2]["queries"]["en"] = "what is a reciprocal?"
    assert check(data) == ["q03: question also used by q01: 'what is a reciprocal?'"]


def test_source_commit_must_match_the_manifest() -> None:
    data = valid()
    data["source_commit"] = "0123456789ab"
    assert check(data) == [
        "source_commit 0123456789ab does not match the manifest commit 38cae454e644"
    ]


def test_split_sizes_follow_the_design() -> None:
    data = valid()
    data["items"][2]["split"] = "dev"
    data["out_of_scope"][1]["split"] = "dev"
    errors = check(data)
    assert "2 items in dev, expected 1" in errors
    assert "1 items in test, expected 2" in errors
    assert "no out-of-scope question in test" in errors
