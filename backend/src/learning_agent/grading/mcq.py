"""Grade a multiple-choice answer: compare option ids, map a wrong option to its misconception."""

from learning_agent.grading.result import GradeResult
from learning_agent.spec.schema import MultipleChoiceSpec


def grade_multiple_choice(spec: MultipleChoiceSpec, selected_option_id: str) -> GradeResult:
    if selected_option_id not in {o.id for o in spec.payload.options}:
        return GradeResult(correct=False, normalized_answer=None, parse_error="unknown_option")
    key = spec.answer_key
    misconception = key.option_misconception.get(selected_option_id)
    return GradeResult(
        correct=selected_option_id == key.correct_id,
        normalized_answer=selected_option_id,
        matched_misconceptions=[misconception] if misconception else [],
    )
