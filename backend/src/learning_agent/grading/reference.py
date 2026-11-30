"""What a student who is right submits, for every activity type (tests, later the simulator)."""

from fractions import Fraction

from learning_agent.grading.others import Answer
from learning_agent.mathx.numbers import NumberForm
from learning_agent.mathx.parse import format_answer
from learning_agent.spec.schema import (
    ActivitySpec,
    FractionModelSpec,
    MultipleChoiceSpec,
    NumberLineSpec,
    NumericInputSpec,
    OrderingSpec,
)


def typed(value: Fraction, form: NumberForm) -> str:
    """`value` written as the student would type it in `form`."""
    if value.denominator == 1:
        return format_answer(value, "integer")
    if form == "mixed" and value < 1:
        return format_answer(value, "fraction")
    return format_answer(value, form)


def reference_answer(spec: ActivitySpec) -> Answer:
    if isinstance(spec, MultipleChoiceSpec):
        return spec.answer_key.correct_id
    if isinstance(spec, NumericInputSpec):
        return typed(spec.answer_key.value, spec.payload.expected_form)
    if isinstance(spec, NumberLineSpec):
        return typed(spec.answer_key.value, "fraction")
    if isinstance(spec, FractionModelSpec):
        return str(spec.answer_key.value * spec.payload.parts)
    if isinstance(spec, OrderingSpec):
        return list(spec.answer_key.order)
    return [
        typed(v, s.expected_form)
        for v, s in zip(spec.answer_key.steps, spec.payload.steps, strict=True)
    ]
