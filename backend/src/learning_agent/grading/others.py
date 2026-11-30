"""Graders of step by step, number line, fraction model and ordering (07 §7.1, M5).

All deterministic; answers are parsed with the whitelist parser of `mathx` (rules/backend.md).
"""

from learning_agent.domain import MisconceptionCatalog
from learning_agent.grading.numeric import form_accepted
from learning_agent.grading.result import GradeResult
from learning_agent.mathx.parse import AnswerParseError, parse_answer
from learning_agent.spec.schema import (
    FractionModelSpec,
    NumberLineSpec,
    OrderingSpec,
    StepByStepSpec,
)

type Answer = str | list[str]


def _invalid(code: str = "invalid", step: int | None = None) -> GradeResult:
    return GradeResult(
        correct=False, normalized_answer=None, parse_error=code, step_index_failed=step
    )


def grade_step_by_step(
    spec: StepByStepSpec, answer: Answer, catalog: MisconceptionCatalog
) -> GradeResult:
    """Grade the steps in order and stop at the first wrong one (`step_index_failed`).

    A wrong last step is matched against the misconception rules of the whole problem.
    """
    steps = spec.payload.steps
    if isinstance(answer, str) or len(answer) != len(steps):
        return _invalid("wrong_step_count")
    normalized: list[str] = []
    for i, (step, raw, expected) in enumerate(
        zip(steps, answer, spec.answer_key.steps, strict=True)
    ):
        try:
            parsed = parse_answer(raw)
        except AnswerParseError as exc:
            return _invalid(exc.code, i)
        normalized.append(str(parsed.value))
        if parsed.value == expected:
            if form_accepted(parsed.literal, step.expected_form, False):
                continue
            return GradeResult(
                correct=False,
                normalized_answer=";".join(normalized),
                step_index_failed=i,
                form_mismatch=True,
            )
        last = i == len(steps) - 1
        return GradeResult(
            correct=False,
            normalized_answer=";".join(normalized),
            step_index_failed=i,
            matched_misconceptions=(
                catalog.matching(spec.problem, parsed.value, spec.skill_ids) if last else []
            ),
        )
    return GradeResult(correct=True, normalized_answer=";".join(normalized))


def grade_number_line(spec: NumberLineSpec, answer: Answer) -> GradeResult:
    if not isinstance(answer, str):
        return _invalid()
    try:
        value = parse_answer(answer).value
    except AnswerParseError as exc:
        return _invalid(exc.code)
    return GradeResult(correct=value == spec.answer_key.value, normalized_answer=str(value))


def grade_fraction_model(spec: FractionModelSpec, answer: Answer) -> GradeResult:
    """`answer` is the number of shaded parts."""
    if not isinstance(answer, str) or not answer.strip().isdigit():
        return _invalid()
    shaded = int(answer.strip())
    if shaded > spec.payload.parts:
        return _invalid("out_of_range")
    value_ok = shaded * spec.answer_key.value.denominator == (
        spec.answer_key.value.numerator * spec.payload.parts
    )
    return GradeResult(correct=value_ok, normalized_answer=f"{shaded}/{spec.payload.parts}")


def grade_ordering(spec: OrderingSpec, answer: Answer) -> GradeResult:
    """`answer` lists every item id once, in the order the student chose."""
    ids = [i.id for i in spec.payload.items]
    if isinstance(answer, str) or sorted(answer) != sorted(ids):
        return _invalid()
    return GradeResult(
        correct=tuple(answer) == spec.answer_key.order, normalized_answer=",".join(answer)
    )
