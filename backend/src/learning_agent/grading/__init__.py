"""Deterministic grading of student responses against a spec (07 §5.1, §9.1; ADR-03).

Never imports `llm`.
"""

from learning_agent.domain import MisconceptionCatalog
from learning_agent.grading.mcq import grade_multiple_choice
from learning_agent.grading.numeric import grade_numeric_input
from learning_agent.grading.result import GradeResult
from learning_agent.spec.schema import ActivitySpec, MultipleChoiceSpec


def grade(spec: ActivitySpec, answer: str, catalog: MisconceptionCatalog) -> GradeResult:
    """Grade `answer` (an option id or the typed text) with the grader of `spec.type`."""
    if isinstance(spec, MultipleChoiceSpec):
        return grade_multiple_choice(spec, answer)
    return grade_numeric_input(spec, answer, catalog)


__all__ = ["GradeResult", "grade", "grade_multiple_choice", "grade_numeric_input"]
