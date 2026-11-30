"""Seam 2 (M1 spec): `load_misconceptions` -> catalog. Ticket 02: skills, rules, examples."""

from fractions import Fraction
from pathlib import Path

import pytest

from learning_agent.domain import CurriculumError, SkillGraph, load_misconceptions, load_skills
from learning_agent.domain.misconceptions import (
    DEFAULT_MISCONCEPTIONS,
    DEFAULT_SOURCES,
    read_source_ids,
)
from learning_agent.domain.rules import RULES, Rule
from learning_agent.kb.skill_map import DEFAULT_SKILLS
from learning_agent.mathx.problem import parse_problem


@pytest.fixture(scope="module")
def skills() -> SkillGraph:
    return load_skills(DEFAULT_SKILLS)


ENTRY = """\
misconceptions:
  - id: MC_ADD_NUM_AND_DEN
    rule_id: {rule_id}
    skill_ids: [{skill}]
    description_vi: Cộng tử với tử, mẫu với mẫu
    remediation_vi: Quy đồng rồi cộng tử số.
    sources: {sources}
    examples:
      - {{problem: "{problem}", wrong_answer: "{wrong}"}}
      - {{problem: "1/5 + 2/5", wrong_answer: "3/10"}}
{more}"""


def write(tmp_path: Path, **fields: str) -> Path:
    values = {
        "rule_id": "add_num_and_den",
        "skill": "frac.add_sub.unlike_den",
        "problem": "1/2 + 1/3",
        "wrong": "2/5",
        "sources": "[{id: S1, cite: Ví dụ}]",
        "more": '      - {problem: "2/3 + 1/4", wrong_answer: "3/7"}\n',
    } | fields
    path = tmp_path / "misconceptions.yaml"
    path.write_text(ENTRY.format(**values), encoding="utf-8")
    return path


def test_real_catalog_loads(skills: SkillGraph) -> None:
    catalog = load_misconceptions(DEFAULT_MISCONCEPTIONS, skills)
    assert "MC_ADD_NUM_AND_DEN" in [m.id for m in catalog]


def test_valid_entry_loads_and_is_found_by_skill(tmp_path: Path, skills: SkillGraph) -> None:
    catalog = load_misconceptions(write(tmp_path), skills)
    assert [m.id for m in catalog.for_skills(["frac.add_sub.unlike_den"])] == ["MC_ADD_NUM_AND_DEN"]
    assert catalog.for_skills(["frac.mul"]) == []


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"skill": "frac.nope"}, "unknown skills"),
        ({"rule_id": "no_such_rule"}, "not registered"),
        ({"wrong": "5/6"}, "gives 2/5"),
        ({"problem": "1/2 × 1/3"}, "does not apply to 'mul'"),
        ({"problem": "1/2 plus 1/3"}, "not 'a op b'"),
        ({"wrong": "2/x"}, "invalid"),
        ({"more": ""}, "MC_ADD_NUM_AND_DEN: needs at least 3 examples, has 2"),
        ({"sources": "[]"}, "MC_ADD_NUM_AND_DEN: needs at least one source"),
        (
            {"problem": "0/1 + 0/1", "wrong": "0"},
            "MC_ADD_NUM_AND_DEN: example .* correct answer here",
        ),
    ],
)
def test_inconsistent_entry_fails_to_load(
    tmp_path: Path, skills: SkillGraph, fields: dict[str, str], message: str
) -> None:
    with pytest.raises(CurriculumError, match=message):
        load_misconceptions(write(tmp_path, **fields), skills)


def test_duplicate_id_fails_to_load(tmp_path: Path, skills: SkillGraph) -> None:
    path = write(tmp_path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text + text.split("misconceptions:\n", 1)[1], encoding="utf-8")
    with pytest.raises(CurriculumError, match="MC_ADD_NUM_AND_DEN: duplicate id"):
        load_misconceptions(path, skills)


def test_unknown_source_fails_only_when_source_ids_given(
    tmp_path: Path, skills: SkillGraph
) -> None:
    path = write(tmp_path)
    load_misconceptions(path, skills)
    load_misconceptions(path, skills, source_ids={"S1"})
    with pytest.raises(CurriculumError, match=r"MC_ADD_NUM_AND_DEN: sources \['S1'\] not in"):
        load_misconceptions(path, skills, source_ids={"S2"})


def test_read_source_ids_reads_first_column(tmp_path: Path) -> None:
    md = tmp_path / "sources.md"
    md.write_text(
        "| ID | T |\n|---|---|\n| S1 | a |\n| S12b | S99 |\n| x | S5 |\n", encoding="utf-8"
    )
    assert read_source_ids(md) == {"S1", "S12b"}


def test_real_catalog_sources_exist_in_sources_md(skills: SkillGraph) -> None:
    if not DEFAULT_SOURCES.exists():
        pytest.skip("docs/research/sources.md is not available (private docs/)")
    load_misconceptions(DEFAULT_MISCONCEPTIONS, skills, source_ids=read_source_ids(DEFAULT_SOURCES))


def test_colliding_rules_both_match_in_file_order(
    tmp_path: Path, skills: SkillGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = RULES["add_num_and_den"]
    monkeypatch.setitem(
        RULES, "twin", Rule("twin", base.ops, base.apply_fn, lambda p: False, "never")
    )
    path = write(tmp_path)
    text = path.read_text(encoding="utf-8")
    twin = text.split("misconceptions:\n", 1)[1].replace("MC_ADD_NUM_AND_DEN", "MC_TWIN")
    twin = twin.replace("rule_id: add_num_and_den", "rule_id: twin")
    path.write_text(text + twin, encoding="utf-8")
    catalog = load_misconceptions(path, skills)
    problem = parse_problem("1/2 + 1/3")
    assert catalog.matching(problem, Fraction(2, 5), ["frac.add_sub.unlike_den"]) == [
        "MC_ADD_NUM_AND_DEN",
        "MC_TWIN",
    ]
