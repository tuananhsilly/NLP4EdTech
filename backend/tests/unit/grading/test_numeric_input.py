"""Seam 1 (M1 spec): `grade(spec, answer, catalog)` for numeric input, end to end."""

from fractions import Fraction
from typing import Any

import pytest
from pydantic import ValidationError

from learning_agent.domain import MisconceptionCatalog, load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.grading import grade
from learning_agent.kb.skill_map import DEFAULT_SKILLS
from learning_agent.mathx.problem import Problem
from learning_agent.spec.schema import NumericInputSpec, PublicNumericInputSpec


@pytest.fixture(scope="module")
def catalog() -> MisconceptionCatalog:
    return load_misconceptions(DEFAULT_MISCONCEPTIONS, load_skills(DEFAULT_SKILLS))


def spec_data(op: str = "add", operands: tuple[str, str] = ("1/2", "1/3")) -> dict[str, Any]:
    value = Problem.model_validate({"op": op, "operands": operands}).value()
    return {
        "spec_version": "0.1",
        "id": "ni-frac-add-001",
        "type": "numeric_input",
        "skill_ids": ["frac.add_sub.unlike_den"],
        "difficulty": 2,
        "prompt_vi": "Tính: $\\frac{1}{2} + \\frac{1}{3}$ = ?",
        "problem": {"op": op, "operands": list(operands)},
        "payload": {"expected_form": "fraction"},
        "answer_key": {"value": str(value)},
        "feedback": {"by_misconception": {"MC_ADD_NUM_AND_DEN": "Không cộng mẫu số."}},
        "provenance": {"generator": "template", "template_id": "add_unlike", "model": "m"},
    }


def make_spec(**kwargs: Any) -> NumericInputSpec:
    return NumericInputSpec.model_validate(spec_data(**kwargs))


def test_correct_answer(catalog: MisconceptionCatalog) -> None:
    result = grade(make_spec(), "5/6", catalog)
    assert result.correct
    assert result.normalized_answer == "5/6"
    assert result.matched_misconceptions == []


def test_wrong_answer_from_a_rule_carries_the_misconception(catalog: MisconceptionCatalog) -> None:
    result = grade(make_spec(), "2/5", catalog)
    assert not result.correct
    assert result.matched_misconceptions == ["MC_ADD_NUM_AND_DEN"]


def test_wrong_answer_matches_by_value_not_by_writing(catalog: MisconceptionCatalog) -> None:
    assert grade(make_spec(), "4/10", catalog).matched_misconceptions == ["MC_ADD_NUM_AND_DEN"]


def test_wrong_answer_no_rule_explains(catalog: MisconceptionCatalog) -> None:
    result = grade(make_spec(), "1/2", catalog)
    assert (result.correct, result.matched_misconceptions, result.parse_error) == (False, [], None)


def test_rules_of_other_operations_do_not_match(catalog: MisconceptionCatalog) -> None:
    # 1/2 × 1/3: add_num_and_den would give 2/5, but it only applies to addition
    assert grade(make_spec(op="mul"), "2/5", catalog).matched_misconceptions == []


@pytest.mark.parametrize(
    ("raw", "code"), [("3/a", "invalid"), ("", "empty"), ("1/0", "zero_denominator")]
)
def test_unreadable_answer_is_a_parse_error_not_a_wrong_answer(
    catalog: MisconceptionCatalog, raw: str, code: str
) -> None:
    result = grade(make_spec(), raw, catalog)
    assert (result.correct, result.parse_error, result.normalized_answer) == (False, code, None)
    assert result.matched_misconceptions == []


def test_answer_key_must_equal_the_problem_value() -> None:
    data = spec_data()
    data["answer_key"] = {"value": "2/5"}
    with pytest.raises(ValidationError, match="answer_key.value"):
        NumericInputSpec.model_validate(data)


def test_negative_answers_are_out_of_scope() -> None:
    with pytest.raises(ValidationError, match="non-negative"):
        make_spec(op="sub", operands=("1/3", "1/2"))


def test_public_spec_has_no_answer_key_feedback_or_model() -> None:
    public = make_spec().to_public()
    dumped = public.model_dump()
    assert "answer_key" not in dumped and "feedback" not in dumped
    assert "model" not in dumped["provenance"]
    assert public.payload.expected_form == "fraction"


def test_public_spec_rejects_server_only_fields() -> None:
    with pytest.raises(ValidationError):
        PublicNumericInputSpec.model_validate(spec_data())


def test_problem_value_is_exact() -> None:
    assert make_spec().answer_key.value == Fraction(5, 6)
