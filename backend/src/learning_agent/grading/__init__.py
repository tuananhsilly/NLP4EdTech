"""Deterministic grading of student responses against a spec (07 §5.1, §9.1; ADR-03).

Never imports `llm`.
"""

from learning_agent.domain import MisconceptionCatalog
from learning_agent.grading.mcq import grade_multiple_choice
from learning_agent.grading.numeric import grade_numeric_input
from learning_agent.grading.others import (
    Answer,
    grade_fraction_model,
    grade_number_line,
    grade_ordering,
    grade_step_by_step,
)
from learning_agent.grading.result import GradeResult
from learning_agent.spec.schema import (
    ActivitySpec,
    FractionModelSpec,
    MultipleChoiceSpec,
    NumberLineSpec,
    OrderingSpec,
    StepByStepSpec,
)


def grade(spec: ActivitySpec, answer: Answer, catalog: MisconceptionCatalog) -> GradeResult:
    """Grade `answer` (an option id, typed text, or a list for ordering and steps)."""
    if isinstance(spec, StepByStepSpec):
        return grade_step_by_step(spec, answer, catalog)
    if isinstance(spec, NumberLineSpec):
        return grade_number_line(spec, answer)
    if isinstance(spec, FractionModelSpec):
        return grade_fraction_model(spec, answer)
    if isinstance(spec, OrderingSpec):
        return grade_ordering(spec, answer)
    if isinstance(answer, list):
        return GradeResult(correct=False, normalized_answer=None, parse_error="invalid")
    if isinstance(spec, MultipleChoiceSpec):
        return grade_multiple_choice(spec, answer)
    return grade_numeric_input(spec, answer, catalog)


__all__ = ["Answer", "GradeResult", "grade", "grade_multiple_choice", "grade_numeric_input"]
