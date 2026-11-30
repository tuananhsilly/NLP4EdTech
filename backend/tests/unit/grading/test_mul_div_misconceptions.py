"""Seam 1 (M1 spec): `grade()` matches the multiplication, division and mixed-number rules."""

from typing import Any

import pytest

from learning_agent.domain import MisconceptionCatalog, load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.domain.rules import RULES
from learning_agent.grading import grade
from learning_agent.kb.skill_map import DEFAULT_SKILLS
from learning_agent.mathx.problem import parse_problem
from learning_agent.spec.schema import NumericInputSpec

MUL_DIV_RULES = [
    "mul_keep_common_den",
    "div_keep_common_den",
    "div_invert_dividend",
    "mul_invert_second",
    "mixed_mul_parts",
    "mixed_div_parts",
]


@pytest.fixture(scope="module")
def catalog() -> MisconceptionCatalog:
    return load_misconceptions(DEFAULT_MISCONCEPTIONS, load_skills(DEFAULT_SKILLS))


def make_spec(problem: str, skill_id: str, form: str = "fraction") -> NumericInputSpec:
    p = parse_problem(problem)
    data: dict[str, Any] = {
        "spec_version": "0.1",
        "id": "ni-frac-muldiv-001",
        "type": "numeric_input",
        "skill_ids": [skill_id],
        "difficulty": 2,
        "prompt_vi": f"Tính: {problem} = ?",
        "problem": {"op": p.op, "operands": [str(v) for v in p.operands]},
        "payload": {"expected_form": form},
        "answer_key": {"value": str(p.value())},
        "provenance": {"generator": "template", "template_id": "mul_div", "model": "m"},
    }
    return NumericInputSpec.model_validate(data)


@pytest.mark.parametrize(
    ("problem", "skill_id", "wrong", "misconception"),
    [
        ("3/5 × 1/2", "frac.mul", "30/10", "MC_MUL_KEEP_COMMON_DEN"),
        ("3/5 : 2/5", "frac.div", "3/10", "MC_DIV_KEEP_COMMON_DEN"),
        ("3/4 : 1/7", "frac.div", "4/21", "MC_DIV_INVERT_DIVIDEND"),
        ("1/2 × 1/4", "frac.mul", "2", "MC_MUL_INVERT_SECOND"),
        ("2 1/2 × 3 1/3", "frac.mixed.ops", "6 1/6", "MC_MIXED_MUL_PARTS"),
        ("4 1/2 : 2 1/4", "frac.mixed.ops", "4", "MC_MIXED_DIV_PARTS"),
    ],
)
def test_wrong_answer_carries_the_misconception(
    catalog: MisconceptionCatalog, problem: str, skill_id: str, wrong: str, misconception: str
) -> None:
    result = grade(make_spec(problem, skill_id), wrong, catalog)
    assert not result.correct
    assert result.matched_misconceptions == [misconception]


def test_correct_mixed_number_product_matches_nothing(catalog: MisconceptionCatalog) -> None:
    result = grade(make_spec("2 1/2 × 3 1/3", "frac.mixed.ops", "mixed"), "8 1/3", catalog)
    assert (result.correct, result.matched_misconceptions) == (True, [])


@pytest.mark.parametrize("problem", ["1/2 × 2 1/4", "3 × 2 1/4", "1/2 : 2 1/4", "4 : 2 1/4"])
def test_mixed_rules_need_two_mixed_numbers(problem: str) -> None:
    p = parse_problem(problem)
    assert RULES["mixed_mul_parts"].apply(p) is None
    assert RULES["mixed_div_parts"].apply(p) is None
