"""Seam 2 (M1 spec): `load_misconceptions` -> catalog. Ticket 02: skills, rules, examples."""

from pathlib import Path
from textwrap import dedent

import pytest

from learning_agent.domain import CurriculumError, SkillGraph, load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.kb.skill_map import DEFAULT_SKILLS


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
    examples:
      - {{problem: "{problem}", wrong_answer: "{wrong}"}}
"""


def write(tmp_path: Path, **fields: str) -> Path:
    values = {
        "rule_id": "add_num_and_den",
        "skill": "frac.add_sub.unlike_den",
        "problem": "1/2 + 1/3",
        "wrong": "2/5",
    } | fields
    path = tmp_path / "misconceptions.yaml"
    path.write_text(dedent(ENTRY.format(**values)), encoding="utf-8")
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
    ],
)
def test_inconsistent_entry_fails_to_load(
    tmp_path: Path, skills: SkillGraph, fields: dict[str, str], message: str
) -> None:
    with pytest.raises(CurriculumError, match=message):
        load_misconceptions(write(tmp_path, **fields), skills)
