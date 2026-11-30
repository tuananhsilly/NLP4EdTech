"""Seam 1 (M1 spec), ticket 03: answer-form rules (M1-D13) and `form_mismatch` through `grade`."""

from fractions import Fraction
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from learning_agent.domain import MisconceptionCatalog, load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.grading import grade
from learning_agent.kb.skill_map import DEFAULT_SKILLS
from learning_agent.mathx.numbers import NumberForm
from learning_agent.mathx.parse import format_answer
from learning_agent.mathx.problem import Op, Problem
from learning_agent.spec.schema import NumericInputSpec

CATALOG = load_misconceptions(DEFAULT_MISCONCEPTIONS, load_skills(DEFAULT_SKILLS))


@pytest.fixture(scope="module")
def catalog() -> MisconceptionCatalog:
    return CATALOG


def make_spec(
    op: str, operands: tuple[str, str], form: str, accept_unsimplified: bool = False
) -> NumericInputSpec:
    value = Problem.model_validate({"op": op, "operands": operands}).value()
    data: dict[str, Any] = {
        "spec_version": "0.1",
        "id": "ni-forms-001",
        "type": "numeric_input",
        "skill_ids": ["frac.add_sub.unlike_den"],
        "difficulty": 2,
        "prompt_vi": "Tính",
        "problem": {"op": op, "operands": list(operands)},
        "payload": {"expected_form": form, "accept_unsimplified": accept_unsimplified},
        "answer_key": {"value": str(value)},
        "feedback": {"by_misconception": {}},
        "provenance": {"generator": "template", "template_id": "t", "model": "m"},
    }
    return NumericInputSpec.model_validate(data)


Prob = tuple[str, tuple[str, str]]
HALF: Prob = ("add", ("1/4", "1/4"))
THREE_HALVES: Prob = ("add", ("3/4", "3/4"))
ONE: Prob = ("add", ("1/4", "3/4"))
TWO: Prob = ("mul", ("4", "1/2"))
ELEVEN_QUARTERS: Prob = ("add", ("5/4", "3/2"))
HALF_DEC: Prob = ("mul", ("1", "1/2"))

# (problem, expected_form, accept_unsimplified, answer, correct)
CASES: list[tuple[Prob, str, bool, str, bool]] = [
    (HALF, "fraction", False, "1/2", True),
    (HALF, "fraction", False, "2/4", False),
    (HALF, "fraction", True, "2/4", True),
    (HALF, "fraction", False, "0,5", False),
    (THREE_HALVES, "fraction", False, "1 1/2", False),
    (ONE, "fraction", False, "1", True),
    (ONE, "fraction", False, "4/4", False),
    (ONE, "fraction", True, "4/4", True),
    (ELEVEN_QUARTERS, "mixed", False, "2 3/4", True),
    (ELEVEN_QUARTERS, "mixed", False, "11/4", False),
    (ELEVEN_QUARTERS, "mixed", True, "11/4", False),
    (ELEVEN_QUARTERS, "mixed", False, "2,75", False),
    (THREE_HALVES, "mixed", False, "1 1/2", True),
    (THREE_HALVES, "mixed", False, "1 2/4", False),
    (THREE_HALVES, "mixed", True, "1 2/4", True),
    (THREE_HALVES, "mixed", True, "0 6/4", False),
    (ELEVEN_QUARTERS, "mixed", True, "1 7/4", False),
    (ONE, "mixed", False, "1", True),
    (HALF, "mixed", False, "1/2", True),
    (HALF, "mixed", False, "2/4", False),
    (HALF, "mixed", True, "2/4", True),
    (TWO, "integer", False, "2", True),
    (TWO, "integer", False, "4/2", False),
    (TWO, "integer", True, "4/2", True),
    (TWO, "integer", True, "2,0", False),
    (TWO, "integer", True, "1 2/2", False),
    (HALF_DEC, "decimal", False, "0,5", True),
    (HALF_DEC, "decimal", False, "0.5", True),
    (HALF_DEC, "decimal", False, "0,50", True),
    (HALF_DEC, "decimal", False, "1/2", False),
    (HALF_DEC, "decimal", True, "1/2", False),
    (TWO, "decimal", False, "2", True),
    (TWO, "decimal", False, "2,0", True),
]


@pytest.mark.parametrize(("problem", "form", "unsimplified", "answer", "ok"), CASES)
def test_form_rules(
    catalog: MisconceptionCatalog,
    problem: Prob,
    form: str,
    unsimplified: bool,
    answer: str,
    ok: bool,
) -> None:
    result = grade(make_spec(*problem, form, unsimplified), answer, catalog)
    assert result.correct is ok
    assert result.form_mismatch is (not ok)
    assert result.parse_error is None
    assert result.matched_misconceptions == []
    assert result.normalized_answer is not None


def test_wrong_value_is_not_a_form_mismatch(catalog: MisconceptionCatalog) -> None:
    result = grade(make_spec("add", ("1/2", "1/3"), "fraction"), "1/2", catalog)
    assert (result.correct, result.form_mismatch) == (False, False)


def test_wrong_value_in_other_writing_still_matches_misconception(
    catalog: MisconceptionCatalog,
) -> None:
    result = grade(make_spec("add", ("1/2", "1/3"), "fraction"), "4/10", catalog)
    assert result.matched_misconceptions == ["MC_ADD_NUM_AND_DEN"]
    assert not result.form_mismatch


def test_negative_answer_is_wrong_not_a_parse_error(catalog: MisconceptionCatalog) -> None:
    result = grade(make_spec("add", ("1/2", "1/3"), "fraction"), "-1/6", catalog)
    assert (result.correct, result.parse_error, result.form_mismatch) == (False, None, False)
    assert result.normalized_answer == "-1/6"


_fractions = st.builds(Fraction, st.integers(0, 30), st.integers(1, 12))


@given(st.sampled_from(("add", "sub", "mul", "div")), _fractions, _fractions, st.data())
def test_formatted_answer_is_always_correct(
    op: Op, a: Fraction, b: Fraction, data: st.DataObject
) -> None:
    if op == "div" and b == 0:
        return
    value = Problem(op=op, operands=(a, b)).value()
    if value < 0:
        return
    forms: list[NumberForm] = []
    for form in ("integer", "fraction", "mixed", "decimal"):
        try:
            format_answer(value, form)
        except ValueError:
            continue
        forms.append(form)
    form = data.draw(st.sampled_from(forms))
    spec = make_spec(op, (str(a), str(b)), form)
    assert grade(spec, format_answer(value, form), CATALOG).correct
