"""Interactive Spec of the data contract (07 §7.1, ADR-14): multiple choice and numeric input.

Each type has two models on one base: the server model (holds the answer key) and the public
model (the only one sent to the client). The public model has `extra="forbid"`, so a
server-only field cannot reach it unnoticed. `Problem` lives in `mathx` (re-exported here).
"""

from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from learning_agent.domain import MisconceptionId, SkillId
from learning_agent.mathx.arith import ArithmeticParseError, parse_number_expr
from learning_agent.mathx.numbers import NumberForm
from learning_agent.mathx.problem import Problem as Problem  # re-export (ADR-14 §2)

OptionId = Annotated[str, Field(pattern=r"^[A-Z]$")]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Option(_Frozen):
    id: OptionId
    display: str = Field(min_length=1)  # shown to the student, e.g. "5/6"


class MultipleChoicePayload(_Frozen):
    options: tuple[Option, ...] = Field(min_length=2)


class MultipleChoiceAnswerKey(_Frozen):
    correct_id: OptionId
    option_misconception: dict[OptionId, MisconceptionId] = {}


class Feedback(_Frozen):
    by_option: dict[OptionId, str] = {}
    by_misconception: dict[MisconceptionId, str] = {}
    default: str | None = None


class Hint(_Frozen):
    level: int = Field(ge=1, le=3)  # 3 = strongest hint, still without the answer
    text_vi: str = Field(min_length=1)


class GroundingRef(_Frozen):
    chunk_id: str


class PublicProvenance(_Frozen):
    generator: Literal["template", "llm", "template+llm"]
    template_id: str | None = None
    prompt_version: str | None = None
    ingest_run_id: str | None = None


class Provenance(PublicProvenance):
    model: str | None = None  # server only (07 §7.1)


class _ActivityBase(_Frozen):
    """Fields every activity type shares (07 §7.1, ADR-14)."""

    spec_version: Literal["0.1"]
    id: str = Field(min_length=1)
    skill_ids: tuple[SkillId, ...] = Field(min_length=1)
    difficulty: int = Field(ge=1, le=5)
    prompt_vi: str = Field(min_length=1)
    problem: Problem
    hints: tuple[Hint, ...] = ()
    grounding: tuple[GroundingRef, ...] = ()


class _MultipleChoiceBase(_ActivityBase):
    type: Literal["multiple_choice"]
    payload: MultipleChoicePayload


class PublicMultipleChoiceSpec(_MultipleChoiceBase):
    """`PublicSpec = ActivitySpec − {answer_key, feedback, provenance.model}` (ADR-14 §4)."""

    provenance: PublicProvenance


class MultipleChoiceSpec(_MultipleChoiceBase):
    answer_key: MultipleChoiceAnswerKey
    feedback: Feedback = Feedback()
    provenance: Provenance

    @model_validator(mode="after")
    def _answer_key_refers_to_options(self) -> Self:
        ids = [o.id for o in self.payload.options]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate option ids: {ids}")
        key = self.answer_key
        if key.correct_id not in ids:
            raise ValueError(f"correct_id {key.correct_id!r} is not an option")
        unknown = set(key.option_misconception) - set(ids)
        if unknown:
            raise ValueError(f"option_misconception names unknown options: {sorted(unknown)}")
        if key.correct_id in key.option_misconception:
            raise ValueError("the correct option cannot carry a misconception")
        return self

    def to_public(self) -> PublicMultipleChoiceSpec:
        data = self.model_dump(
            exclude={"answer_key": True, "feedback": True, "provenance": {"model"}}
        )
        return PublicMultipleChoiceSpec.model_validate(data)


class NumericInputPayload(_Frozen):
    expected_form: NumberForm
    accept_unsimplified: bool = False


class NumericInputAnswerKey(_Frozen):
    value: Fraction


class _NumericInputBase(_ActivityBase):
    type: Literal["numeric_input"]
    payload: NumericInputPayload


class PublicNumericInputSpec(_NumericInputBase):
    """`PublicSpec` of a numeric input: no answer key, feedback or model (ADR-14 §4)."""

    provenance: PublicProvenance


class NumericInputSpec(_NumericInputBase):
    answer_key: NumericInputAnswerKey
    feedback: Feedback = Feedback()
    provenance: Provenance

    @model_validator(mode="after")
    def _answer_key_is_the_problem_value(self) -> Self:
        # Recompute, never trust the key (validator layer 2 preview); MVP is non-negative (M1-D1).
        if self.answer_key.value != self.problem.value():
            raise ValueError(
                f"answer_key.value {self.answer_key.value} != problem value {self.problem.value()}"
            )
        if self.answer_key.value < 0:
            raise ValueError("answers must be non-negative (M1-D1)")
        return self

    def to_public(self) -> PublicNumericInputSpec:
        data = self.model_dump(
            exclude={"answer_key": True, "feedback": True, "provenance": {"model"}}
        )
        return PublicNumericInputSpec.model_validate(data)


type ActivitySpec = MultipleChoiceSpec | NumericInputSpec


def answer_key_is_correct(spec: MultipleChoiceSpec) -> bool:
    """True when exactly the keyed option equals the problem's value (exact Fraction check).

    A tiny preview of validator layer 2 (04 §5): recompute the answer, never trust the key.
    """
    expected = spec.problem.value()
    for option in spec.payload.options:
        try:
            equal = parse_number_expr(option.display) == expected
        except ArithmeticParseError:
            equal = False
        if equal != (option.id == spec.answer_key.correct_id):
            return False
    return True
