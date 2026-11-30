"""M0b spike: the multiple-choice Interactive Spec of 07 §7.1 + ADR-14, end to end in miniature."""

from collections.abc import Callable
from fractions import Fraction
from typing import Any

import pytest
from pydantic import ValidationError

from learning_agent.grading.mcq import grade_multiple_choice
from learning_agent.spec.schema import (
    MultipleChoiceSpec,
    PublicMultipleChoiceSpec,
    answer_key_is_correct,
)


def example() -> dict[str, Any]:
    """The 04 §4.3 example (1/2 + 1/3) rewritten in the 07 §7.1 shape (ADR-14)."""
    return {
        "spec_version": "0.1",
        "id": "mc-frac-add-001",
        "type": "multiple_choice",
        "skill_ids": ["frac.add_sub.unlike_den"],
        "difficulty": 2,
        "prompt_vi": "Tính: $\\frac{1}{2} + \\frac{1}{3}$ = ?",
        "problem": {"op": "add", "operands": ["1/2", "1/3"]},
        "payload": {
            "options": [
                {"id": "A", "display": "5/6"},
                {"id": "B", "display": "2/5"},
                {"id": "C", "display": "2/6"},
                {"id": "D", "display": "1/6"},
            ]
        },
        "answer_key": {
            "correct_id": "A",
            "option_misconception": {
                "B": "MC_ADD_NUM_AND_DEN",
                "C": "MC_ADD_NUM_MULT_DEN",
                "D": "MC_OP_CONFUSION_MULT",
            },
        },
        "feedback": {"by_option": {"B": "Em đã cộng tử với tử và mẫu với mẫu."}},
        "hints": [{"level": 1, "text_vi": "Hai phân số có cùng mẫu số chưa?"}],
        "grounding": [],
        "provenance": {"generator": "template+llm", "template_id": "mc_frac_add_v1", "model": "x"},
    }


def test_example_parses_with_exact_fractions():
    spec = MultipleChoiceSpec.model_validate(example())
    assert spec.problem.operands == (Fraction(1, 2), Fraction(1, 3))
    assert spec.answer_key.correct_id == "A"


def test_public_spec_hides_answer_key_feedback_and_model():
    public = MultipleChoiceSpec.model_validate(example()).to_public()
    dumped = public.model_dump()
    assert "answer_key" not in dumped
    assert "feedback" not in dumped
    assert "model" not in dumped["provenance"]
    assert "MC_ADD_NUM_AND_DEN" not in public.model_dump_json()
    # extra="forbid": a server-only field cannot be smuggled into the client type
    with pytest.raises(ValidationError):
        PublicMultipleChoiceSpec.model_validate({**dumped, "answer_key": example()["answer_key"]})


def test_answer_key_is_checked_against_the_problem_with_fractions():
    assert answer_key_is_correct(MultipleChoiceSpec.model_validate(example()))
    wrong = example()
    wrong["answer_key"]["correct_id"] = "B"
    del wrong["answer_key"]["option_misconception"]["B"]
    assert not answer_key_is_correct(MultipleChoiceSpec.model_validate(wrong))


@pytest.mark.parametrize(
    ("selected", "correct", "misconceptions"),
    [("A", True, []), ("B", False, ["MC_ADD_NUM_AND_DEN"])],
)
def test_grade_maps_options_to_misconceptions(
    selected: str, correct: bool, misconceptions: list[str]
):
    result = grade_multiple_choice(MultipleChoiceSpec.model_validate(example()), selected)
    assert result.correct is correct
    assert result.matched_misconceptions == misconceptions
    assert result.normalized_answer == selected


def _unknown_correct_id(d: dict[str, Any]) -> None:
    d["answer_key"]["correct_id"] = "Z"


def _correct_option_has_misconception(d: dict[str, Any]) -> None:
    d["answer_key"]["option_misconception"]["A"] = "MC_X"


def _misconception_on_unknown_option(d: dict[str, Any]) -> None:
    d["answer_key"]["option_misconception"]["Z"] = "MC_X"


def _duplicate_option_id(d: dict[str, Any]) -> None:
    d["payload"]["options"].append({"id": "A", "display": "1"})


@pytest.mark.parametrize(
    "corrupt",
    [
        _unknown_correct_id,
        _correct_option_has_misconception,
        _misconception_on_unknown_option,
        _duplicate_option_id,
    ],
)
def test_schema_rejects_inconsistent_answer_key(corrupt: Callable[[dict[str, Any]], None]):
    data = example()
    corrupt(data)
    with pytest.raises(ValidationError):
        MultipleChoiceSpec.model_validate(data)
