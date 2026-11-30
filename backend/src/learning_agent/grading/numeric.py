"""Grade a typed numeric answer (07 §9.1): parse, compare values, match misconception rules."""

from learning_agent.domain import MisconceptionCatalog
from learning_agent.grading.result import GradeResult
from learning_agent.mathx.parse import AnswerParseError, parse_answer
from learning_agent.spec.schema import NumericInputSpec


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
        return GradeResult(correct=True, normalized_answer=normalized)
    return GradeResult(
        correct=False,
        normalized_answer=normalized,
        # by value, not by form: "4/10" matches a rule that gives 2/5 (M1-D14)
        matched_misconceptions=catalog.matching(spec.problem, parsed.value, spec.skill_ids),
    )
