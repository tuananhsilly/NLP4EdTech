"""Grade a typed numeric answer (07 §9.1): parse, compare values, match misconception rules."""

from math import gcd

from learning_agent.domain import MisconceptionCatalog
from learning_agent.grading.result import GradeResult
from learning_agent.mathx.numbers import NumberForm, NumberLiteral
from learning_agent.mathx.parse import AnswerParseError, parse_answer
from learning_agent.spec.schema import NumericInputSpec


def form_accepted(
    literal: NumberLiteral, expected_form: NumberForm, accept_unsimplified: bool
) -> bool:
    """M1-D13: may a literal whose value already equals the answer be written this way?"""
    form = literal.form
    num, den = literal.numerator or 0, literal.denominator or 1
    proper = num < den
    lowest = accept_unsimplified or gcd(num, den) == 1
    match expected_form:
        case "fraction":
            return form == "integer" or (form == "fraction" and lowest)
        case "mixed":
            if form == "integer":
                return True
            if form == "mixed":
                return proper and lowest
            # a plain fraction only when the value is below 1 (no whole part to write)
            return form == "fraction" and literal.value < 1 and proper and lowest
        case "integer":
            return form == "integer" or (
                form == "fraction" and literal.value.denominator == 1 and accept_unsimplified
            )
        case "decimal":
            return form in ("decimal", "integer")


def grade_numeric_input(
    spec: NumericInputSpec, raw: str, catalog: MisconceptionCatalog
) -> GradeResult:
    try:
        parsed = parse_answer(raw)
    except AnswerParseError as exc:
        # Not counted as wrong: the student is asked to type the answer again.
        return GradeResult(correct=False, normalized_answer=None, parse_error=exc.code)
    normalized = str(parsed.value)
    if parsed.value == spec.answer_key.value:
        payload = spec.payload
        if form_accepted(parsed.literal, payload.expected_form, payload.accept_unsimplified):
            return GradeResult(correct=True, normalized_answer=normalized)
        return GradeResult(correct=False, normalized_answer=normalized, form_mismatch=True)
    return GradeResult(
        correct=False,
        normalized_answer=normalized,
        # by value, not by form: "4/10" matches a rule that gives 2/5 (M1-D14)
        matched_misconceptions=catalog.matching(spec.problem, parsed.value, spec.skill_ids),
    )
