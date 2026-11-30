"""Interactive Spec of the data contract (07 §7.1, ADR-14): the five activity groups of 04 §4.2.

Types: multiple_choice, numeric_input, step_by_step, number_line, fraction_model, ordering.
`problem` (ADR-14 §2) is required where the activity is a binary operation (multiple choice,
numeric input, step by step) and absent for the manipulatives and ordering (M5, 2026-11-30).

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
    hints: tuple[Hint, ...] = ()
    grounding: tuple[GroundingRef, ...] = ()


class _MultipleChoiceBase(_ActivityBase):
    type: Literal["multiple_choice"]
    problem: Problem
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
    problem: Problem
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


# --- step by step (07 §7.1): typed steps, graded in order, stop at the first wrong one -------


class Step(_Frozen):
    prompt_vi: str = Field(min_length=1)
    expected_form: NumberForm


class StepByStepPayload(_Frozen):
    steps: tuple[Step, ...] = Field(min_length=2, max_length=6)


class StepByStepAnswerKey(_Frozen):
    steps: tuple[Fraction, ...]


class _StepByStepBase(_ActivityBase):
    type: Literal["step_by_step"]
    problem: Problem
    payload: StepByStepPayload


class PublicStepByStepSpec(_StepByStepBase):
    provenance: PublicProvenance


class StepByStepSpec(_StepByStepBase):
    answer_key: StepByStepAnswerKey
    feedback: Feedback = Feedback()
    provenance: Provenance

    @model_validator(mode="after")
    def _one_value_per_step(self) -> Self:
        if len(self.answer_key.steps) != len(self.payload.steps):
            raise ValueError("answer_key.steps must have one value per step")
        return self

    def to_public(self) -> PublicStepByStepSpec:
        data = self.model_dump(
            exclude={"answer_key": True, "feedback": True, "provenance": {"model"}}
        )
        return PublicStepByStepSpec.model_validate(data)


# --- number line (manipulative): place a point on a tick ----------------------------------


class NumberLinePayload(_Frozen):
    start: Fraction
    end: Fraction
    ticks_per_unit: int = Field(ge=1, le=12)  # one tick every 1/ticks_per_unit


class NumberLineAnswerKey(_Frozen):
    value: Fraction  # exactly on a tick: no tolerance needed


class _NumberLineBase(_ActivityBase):
    type: Literal["number_line"]
    problem: None = None  # not a binary operation (ADR-14 §2, M5)
    payload: NumberLinePayload


class PublicNumberLineSpec(_NumberLineBase):
    provenance: PublicProvenance


class NumberLineSpec(_NumberLineBase):
    answer_key: NumberLineAnswerKey
    feedback: Feedback = Feedback()
    provenance: Provenance

    def to_public(self) -> PublicNumberLineSpec:
        data = self.model_dump(
            exclude={"answer_key": True, "feedback": True, "provenance": {"model"}}
        )
        return PublicNumberLineSpec.model_validate(data)


# --- fraction model (manipulative): shade parts of a shape --------------------------------


class FractionModelPayload(_Frozen):
    shape: Literal["circle", "rect"]
    parts: int = Field(ge=2, le=12)


class FractionModelAnswerKey(_Frozen):
    value: Fraction  # the shaded part of the shape; correct when shaded / parts == value


class _FractionModelBase(_ActivityBase):
    type: Literal["fraction_model"]
    problem: None = None  # not a binary operation (ADR-14 §2, M5)
    payload: FractionModelPayload


class PublicFractionModelSpec(_FractionModelBase):
    provenance: PublicProvenance


class FractionModelSpec(_FractionModelBase):
    answer_key: FractionModelAnswerKey
    feedback: Feedback = Feedback()
    provenance: Provenance

    def to_public(self) -> PublicFractionModelSpec:
        data = self.model_dump(
            exclude={"answer_key": True, "feedback": True, "provenance": {"model"}}
        )
        return PublicFractionModelSpec.model_validate(data)


# --- ordering: put items in increasing (or decreasing) order ------------------------------


class OrderingPayload(_Frozen):
    items: tuple[Option, ...] = Field(min_length=2, max_length=6)
    direction: Literal["asc", "desc"]


class OrderingAnswerKey(_Frozen):
    order: tuple[OptionId, ...]


class _OrderingBase(_ActivityBase):
    type: Literal["ordering"]
    problem: None = None  # not a binary operation (ADR-14 §2, M5)
    payload: OrderingPayload


class PublicOrderingSpec(_OrderingBase):
    provenance: PublicProvenance


class OrderingSpec(_OrderingBase):
    answer_key: OrderingAnswerKey
    feedback: Feedback = Feedback()
    provenance: Provenance

    @model_validator(mode="after")
    def _order_is_a_permutation(self) -> Self:
        if sorted(self.answer_key.order) != sorted(i.id for i in self.payload.items):
            raise ValueError("answer_key.order must list every item id once")
        return self

    def to_public(self) -> PublicOrderingSpec:
        data = self.model_dump(
            exclude={"answer_key": True, "feedback": True, "provenance": {"model"}}
        )
        return PublicOrderingSpec.model_validate(data)


type ActivitySpec = Annotated[
    MultipleChoiceSpec
    | NumericInputSpec
    | StepByStepSpec
    | NumberLineSpec
    | FractionModelSpec
    | OrderingSpec,
    Field(discriminator="type"),
]
type PublicActivitySpec = Annotated[
    PublicMultipleChoiceSpec
    | PublicNumericInputSpec
    | PublicStepByStepSpec
    | PublicNumberLineSpec
    | PublicFractionModelSpec
    | PublicOrderingSpec,
    Field(discriminator="type"),
]
type ActivityType = Literal[
    "multiple_choice", "numeric_input", "step_by_step", "number_line", "fraction_model", "ordering"
]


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
