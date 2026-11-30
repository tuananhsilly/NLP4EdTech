"""Add and subtract misconceptions (M1 ticket 06), through `grade(spec, answer, catalog)`."""

from fractions import Fraction
from typing import Any

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from learning_agent.domain import MisconceptionCatalog, load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.grading import grade
from learning_agent.kb.skill_map import DEFAULT_SKILLS
from learning_agent.mathx.problem import Problem, parse_problem
from learning_agent.spec.schema import NumericInputSpec

NEW_IDS = [
    "MC_SUB_NUM_AND_DEN",
    "MC_ADD_SUB_KEEP_ONE_DEN",
    "MC_ADD_SUB_NUM_MUL_DEN",
    "MC_MIXED_SUB_SMALLER_FROM_LARGER",
    "MC_MIXED_SUB_BORROW_KEEP_WHOLE",
]


@pytest.fixture(scope="module")
def catalog() -> MisconceptionCatalog:
    return load_misconceptions(DEFAULT_MISCONCEPTIONS, load_skills(DEFAULT_SKILLS))


def make_spec(problem: str, skill_id: str) -> NumericInputSpec:
    p = parse_problem(problem)
    data: dict[str, Any] = {
        "spec_version": "0.1",
        "id": "ni-frac-addsub-001",
        "type": "numeric_input",
        "skill_ids": [skill_id],
        "difficulty": 2,
        "prompt_vi": f"Tính: {problem} = ?",
        "problem": {"op": p.op, "operands": [str(x) for x in p.operands]},
        "payload": {"expected_form": "fraction"},
        "answer_key": {"value": str(p.value())},
        "feedback": {"by_misconception": {}},
        "provenance": {"generator": "template", "template_id": "add_sub", "model": "m"},
    }
    return NumericInputSpec.model_validate(data)


@pytest.mark.parametrize(
    ("problem", "skill_id", "answer", "expected"),
    [
        ("5/6 - 1/3", "frac.add_sub.unlike_den", "4/3", "MC_SUB_NUM_AND_DEN"),
        ("3/10 + 1/2", "frac.add_sub.unlike_den", "4/10", "MC_ADD_SUB_KEEP_ONE_DEN"),
        ("1/5 + 2/5", "frac.add_sub.like_den", "3/25", "MC_ADD_SUB_NUM_MUL_DEN"),
        ("4 4/12 - 2 7/12", "frac.mixed.ops", "2 3/12", "MC_MIXED_SUB_SMALLER_FROM_LARGER"),
        ("3 1/5 - 1 3/5", "frac.mixed.ops", "2 3/5", "MC_MIXED_SUB_BORROW_KEEP_WHOLE"),
    ],
)
def test_wrong_answer_carries_the_misconception(
    catalog: MisconceptionCatalog, problem: str, skill_id: str, answer: str, expected: str
) -> None:
    result = grade(make_spec(problem, skill_id), answer, catalog)
    assert not result.correct
    assert result.matched_misconceptions == [expected]


def test_rules_that_give_the_same_answer_are_all_reported(catalog: MisconceptionCatalog) -> None:
    # 3 1/4 - 1 3/4: smaller-from-larger and borrow-without-decrement both give 2 2/4
    result = grade(make_spec("3 1/4 - 1 3/4", "frac.mixed.ops"), "2 2/4", catalog)
    assert result.matched_misconceptions == [
        "MC_MIXED_SUB_SMALLER_FROM_LARGER",
        "MC_MIXED_SUB_BORROW_KEEP_WHOLE",
    ]


_fractions = st.builds(Fraction, st.integers(0, 40), st.integers(1, 12))


# Temporary copy of property (b) for this ticket's rules; ticket 04 adds it for every rule.
@pytest.mark.parametrize("misconception_id", ["MC_ADD_NUM_AND_DEN", *NEW_IDS])
@given(data=st.data())
def test_rule_differs_from_the_answer_unless_it_coincides(
    catalog: MisconceptionCatalog, misconception_id: str, data: st.DataObject
) -> None:
    r = catalog.rule_of(misconception_id)
    op = data.draw(st.sampled_from(sorted(r.ops)))
    p = Problem(op=op, operands=(data.draw(_fractions), data.draw(_fractions)))
    assume(p.value() >= 0)  # negative answers are out of scope (M1-D1)
    got = r.apply(p)
    assert got is None or got != p.value() or r.coincides(p)
    if r.coincides(p):
        assert got == p.value()
