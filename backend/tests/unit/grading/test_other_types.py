"""M5: graders and validator checks of step by step, number line, fraction model, ordering."""

import random
from fractions import Fraction

import pytest

from learning_agent.domain import load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.domain.skills import DEFAULT_SKILLS
from learning_agent.grading import grade
from learning_agent.grading.reference import reference_answer
from learning_agent.mathx.problem import Problem
from learning_agent.spec.schema import (
    FractionModelAnswerKey,
    FractionModelPayload,
    FractionModelSpec,
    NumberLineAnswerKey,
    NumberLineSpec,
    Option,
    OrderingAnswerKey,
    OrderingPayload,
    OrderingSpec,
    StepByStepAnswerKey,
    StepByStepSpec,
)
from learning_agent.spec.templates_more import MORE_TEMPLATES, MoreTemplate, generate_more
from learning_agent.spec.validator import validate

SKILLS = load_skills(DEFAULT_SKILLS)
CATALOG = load_misconceptions(DEFAULT_MISCONCEPTIONS, SKILLS)


def _one(template_id: str, seed: int = 1):  # noqa: ANN202
    template = next(t for t in MORE_TEMPLATES if t.template_id == template_id)
    return generate_more(template, CATALOG, SKILLS, random.Random(seed), 1)[0]


@pytest.mark.parametrize("template", MORE_TEMPLATES, ids=lambda t: t.template_id)
def test_every_template_spec_is_valid_and_its_reference_answer_is_correct(
    template: MoreTemplate,
) -> None:
    specs = generate_more(template, CATALOG, SKILLS, random.Random(7), 8)
    assert specs
    for spec in specs:
        assert validate(spec, CATALOG, SKILLS).ok
        assert grade(spec, reference_answer(spec), CATALOG).correct
        assert "answer_key" not in spec.to_public().model_dump_json()


def test_step_by_step_stops_at_the_first_wrong_step_and_diagnoses_the_last() -> None:
    spec = _one("t.steps.add")
    assert isinstance(spec, StepByStepSpec)
    right = reference_answer(spec)
    assert isinstance(right, list)
    wrong_second = [right[0], "99", right[2], right[3]]
    result = grade(spec, wrong_second, CATALOG)
    assert (result.correct, result.step_index_failed) == (False, 1)
    a, b = spec.problem.operands
    add_both = Fraction(a.numerator + b.numerator, a.denominator + b.denominator)
    result = grade(spec, [*right[:3], f"{add_both.numerator}/{add_both.denominator}"], CATALOG)
    assert result.step_index_failed == 3
    assert "MC_ADD_NUM_AND_DEN" in result.matched_misconceptions
    assert grade(spec, right[:2], CATALOG).parse_error == "wrong_step_count"
    assert grade(spec, "5/6", CATALOG).parse_error == "wrong_step_count"


def test_number_line_compares_values() -> None:
    spec = _one("t.nl.proper")
    assert isinstance(spec, NumberLineSpec)
    v = spec.answer_key.value
    assert grade(spec, f"{v.numerator * 2}/{v.denominator * 2}", CATALOG).correct
    assert not grade(spec, "0", CATALOG).correct
    assert grade(spec, "abc", CATALOG).parse_error is not None


def test_fraction_model_compares_the_shaded_part() -> None:
    spec = _one("t.fm.equivalent")
    assert isinstance(spec, FractionModelSpec)
    right = reference_answer(spec)
    assert isinstance(right, str)
    assert grade(spec, right, CATALOG).correct
    assert not grade(spec, str(int(right) + 1), CATALOG).correct
    assert grade(spec, "99", CATALOG).parse_error == "out_of_range"
    assert grade(spec, "-1", CATALOG).parse_error == "invalid"


def test_ordering_compares_the_order() -> None:
    spec = _one("t.order")
    assert isinstance(spec, OrderingSpec)
    right = list(spec.answer_key.order)
    assert grade(spec, right, CATALOG).correct
    assert not grade(spec, right[::-1], CATALOG).correct
    assert grade(spec, right[:-1], CATALOG).parse_error == "invalid"


def test_seeded_faults_of_the_new_types_are_caught() -> None:
    nl = _one("t.nl.proper")
    fm = _one("t.fm.shade")
    order = _one("t.order")
    steps = _one("t.steps.sub")
    assert isinstance(nl, NumberLineSpec) and isinstance(fm, FractionModelSpec)
    assert isinstance(order, OrderingSpec) and isinstance(steps, StepByStepSpec)
    den = nl.payload.ticks_per_unit
    faults = [
        (
            "ANSWER_WRONG",
            nl.model_copy(
                update={"answer_key": NumberLineAnswerKey(value=Fraction(1, den * 2 + 1))}
            ),
        ),
        (
            "ANSWER_WRONG",
            nl.model_copy(update={"answer_key": NumberLineAnswerKey(value=Fraction(2))}),
        ),
        (
            "ANSWER_WRONG",
            fm.model_copy(update={"answer_key": FractionModelAnswerKey(value=Fraction(1, 13))}),
        ),
        (
            "ANSWER_WRONG",
            fm.model_copy(
                update={
                    "payload": FractionModelPayload(shape="rect", parts=11),
                    "answer_key": FractionModelAnswerKey(value=Fraction(1, 2)),
                }
            ),
        ),
        (
            "ANSWER_WRONG",
            order.model_copy(
                update={"answer_key": OrderingAnswerKey(order=order.answer_key.order[::-1])}
            ),
        ),
        (
            "DISTRACTOR_DUPLICATE",
            order.model_copy(
                update={
                    "payload": OrderingPayload(
                        items=(Option(id="A", display="1/2"), Option(id="B", display="2/4")),
                        direction="asc",
                    ),
                    "answer_key": OrderingAnswerKey(order=("A", "B")),
                }
            ),
        ),
        (
            "ANSWER_WRONG",
            steps.model_copy(
                update={
                    "answer_key": StepByStepAnswerKey(
                        steps=(*steps.answer_key.steps[:-1], Fraction(1, 97))
                    )
                }
            ),
        ),
        ("SKILL_MISMATCH", fm.model_copy(update={"skill_ids": ("frac.compare",)})),
        ("SKILL_MISMATCH", steps.model_copy(update={"skill_ids": ("frac.mul",)})),
        (
            "VALUE_OUT_OF_SCOPE",
            steps.model_copy(
                update={"problem": Problem(op="add", operands=(Fraction(1, 997), Fraction(1, 991)))}
            ),
        ),
    ]
    for code, bad in faults:
        assert code in validate(bad, CATALOG, SKILLS).codes(), code
