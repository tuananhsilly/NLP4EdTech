"""Smoke tests for the misconception review table (M1-D15)."""

from pathlib import Path

import pytest

from learning_agent.domain import SkillGraph, load_misconceptions, load_skills
from learning_agent.domain.review import main, render_review
from learning_agent.domain.skills import DEFAULT_SKILLS

YAML = """\
misconceptions:
  - id: MC_ADD_NUM_AND_DEN
    rule_id: add_num_and_den
    skill_ids: [frac.add_sub.unlike_den]
    description_vi: Cộng tử với tử | mẫu với mẫu
    remediation_vi: Quy đồng rồi cộng tử số.
    sources:
      - {id: S100, cite: "Tác giả (2000)"}
    examples:
      - {problem: "1/2 + 1/3", wrong_answer: "2/5"}
      - {problem: "1/4 + 1/4", wrong_answer: "2/8"}
      - {problem: "2/3 + 1/5", wrong_answer: "3/8"}
"""


@pytest.fixture(scope="module")
def skills() -> SkillGraph:
    return load_skills(DEFAULT_SKILLS)


def test_render_review_has_table_and_details(tmp_path: Path, skills: SkillGraph) -> None:
    path = tmp_path / "misconceptions.yaml"
    path.write_text(YAML, encoding="utf-8")
    catalog = load_misconceptions(path, skills)
    text = render_review(catalog, skills)
    assert "| ID | Kỹ năng | Mô tả |" in text
    assert text.count("| MC_ADD_NUM_AND_DEN |") == 1
    assert "Cộng tử với tử \\| mẫu với mẫu" in text
    assert skills.get("frac.add_sub.unlike_den").name_vi in text
    assert "S100 (Tác giả (2000))" in text
    assert "| 1/2 + 1/3 | 2/5 | 5/6 |" in text
    assert catalog.rule_of("MC_ADD_NUM_AND_DEN").coincides_vi in text
    assert "hỗn số" in text


def test_main_writes_file(tmp_path: Path) -> None:
    out = tmp_path / "review.md"
    assert main(["--out", str(out)]) == 0
    assert "MC_ADD_NUM_AND_DEN" in out.read_text(encoding="utf-8")
