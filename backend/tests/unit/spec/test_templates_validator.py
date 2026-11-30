"""M2: every template spec passes the validator; seeded faulty specs are all caught (07 §10)."""

import random
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from learning_agent.domain import load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.domain.skills import DEFAULT_SKILLS
from learning_agent.grading import grade
from learning_agent.itembank import build_bank
from learning_agent.mathx.parse import format_answer
from learning_agent.mathx.problem import Problem
from learning_agent.spec.schema import (
    Feedback,
    Hint,
    MultipleChoiceAnswerKey,
    MultipleChoicePayload,
    MultipleChoiceSpec,
    NumericInputAnswerKey,
    NumericInputSpec,
    Option,
)
from learning_agent.spec.templates import (
    TEMPLATES,
    generate,
    make_multiple_choice,
    make_numeric_input,
)
from learning_agent.spec.validator import leaks, validate

SKILLS = load_skills(DEFAULT_SKILLS)
CATALOG = load_misconceptions(DEFAULT_MISCONCEPTIONS, SKILLS)


@pytest.fixture(scope="module")
def mcq() -> MultipleChoiceSpec:
    template = next(t for t in TEMPLATES if t.template_id == "t.unlike.add")
    problem = Problem(op="add", operands=(Fraction(1, 2), Fraction(1, 3)))
    spec = make_multiple_choice(template, problem, "x.mc", CATALOG, random.Random(0))
    assert spec is not None
    return spec


@pytest.fixture(scope="module")
def numeric() -> NumericInputSpec:
    template = next(t for t in TEMPLATES if t.template_id == "t.unlike.add")
    problem = Problem(op="add", operands=(Fraction(1, 2), Fraction(1, 3)))
    return make_numeric_input(template, problem, "x.ni", CATALOG)


def test_the_bank_has_300_valid_specs_with_rule_distractors() -> None:
    bank = build_bank(CATALOG, SKILLS)  # raises on any validator error
    assert len(bank) >= 300
    tagged = {
        m
        for s in bank
        if isinstance(s, MultipleChoiceSpec)
        for m in s.answer_key.option_misconception.values()
    }
    assert tagged == {m.id for m in CATALOG}


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), index=st.integers(0, len(TEMPLATES) - 1))
def test_any_seed_gives_valid_specs_and_the_key_grades_correct(seed: int, index: int) -> None:
    mcqs, numerics = generate(TEMPLATES[index], CATALOG, SKILLS, random.Random(seed), 3)
    for spec in [*mcqs, *numerics]:
        assert validate(spec, CATALOG, SKILLS).ok
    for spec in mcqs:
        assert grade(spec, spec.answer_key.correct_id, CATALOG).correct
    for spec in numerics:
        text = format_answer(
            spec.answer_key.value,
            "integer"
            if spec.answer_key.value.denominator == 1
            else spec.payload.expected_form
            if spec.answer_key.value > 1
            else "fraction",
        )
        assert grade(spec, text, CATALOG).correct


def _options(spec: MultipleChoiceSpec, displays: dict[str, str]) -> MultipleChoiceSpec:
    options = tuple(
        Option(id=o.id, display=displays.get(o.id, o.display)) for o in spec.payload.options
    )
    return spec.model_copy(update={"payload": MultipleChoicePayload(options=options)})


def _wrong_id(spec: MultipleChoiceSpec) -> str:
    return next(o.id for o in spec.payload.options if o.id != spec.answer_key.correct_id)


def _faults(mcq: MultipleChoiceSpec, numeric: NumericInputSpec) -> list[tuple[str, object]]:
    key = mcq.answer_key
    wrong = _wrong_id(mcq)
    tagged = next(iter(key.option_misconception))
    other = next(o.id for o in mcq.payload.options if o.id not in (key.correct_id, tagged))
    correct_display = next(o.display for o in mcq.payload.options if o.id == key.correct_id)
    tagged_display = next(o.display for o in mcq.payload.options if o.id == tagged)
    return [
        (
            "ANSWER_WRONG",
            numeric.model_copy(update={"answer_key": NumericInputAnswerKey(value=Fraction(2, 5))}),
        ),
        (
            "ANSWER_WRONG",
            mcq.model_copy(update={"answer_key": MultipleChoiceAnswerKey(correct_id=wrong)}),
        ),
        ("DISTRACTOR_EQUALS_ANSWER", _options(mcq, {wrong: correct_display})),
        ("DISTRACTOR_DUPLICATE", _options(mcq, {other: tagged_display})),
        (
            "DISTRACTOR_RULE_MISMATCH",
            mcq.model_copy(
                update={
                    "answer_key": MultipleChoiceAnswerKey(
                        correct_id=key.correct_id,
                        option_misconception={tagged: "MC_MUL_KEEP_COMMON_DEN"},
                    )
                }
            ),
        ),
        ("OPTION_UNPARSEABLE", _options(mcq, {wrong: "năm phần sáu"})),
        (
            "HINT_LEAKS_ANSWER",
            mcq.model_copy(update={"hints": (Hint(level=1, text_vi="Kết quả là 5/6."),)}),
        ),
        (
            "HINT_LEAKS_ANSWER",
            numeric.model_copy(update={"hints": (Hint(level=1, text_vi="Đáp án: 5/6"),)}),
        ),
        (
            "FEEDBACK_LEAKS_ANSWER",
            numeric.model_copy(update={"feedback": Feedback(default="Phải là 5/6.")}),
        ),
        (
            "HINT_ORDER",
            numeric.model_copy(
                update={"hints": (Hint(level=2, text_vi="a"), Hint(level=1, text_vi="b"))}
            ),
        ),
        ("SKILL_MISMATCH", numeric.model_copy(update={"skill_ids": ("frac.mul",)})),
        ("SKILL_MISMATCH", numeric.model_copy(update={"skill_ids": ("frac.unknown",)})),
        ("DECIMAL_FORMAT", numeric.model_copy(update={"prompt_vi": "Tính 0.5 + 1/3"})),
        ("TEXT_TOO_LONG", numeric.model_copy(update={"prompt_vi": "x" * 400})),
        (
            "VALUE_OUT_OF_SCOPE",
            numeric.model_copy(
                update={
                    "problem": Problem(op="add", operands=(Fraction(1, 997), Fraction(1, 991))),
                    "answer_key": NumericInputAnswerKey(value=Fraction(1, 997) + Fraction(1, 991)),
                }
            ),
        ),
    ]


def test_every_seeded_fault_is_caught(mcq: MultipleChoiceSpec, numeric: NumericInputSpec) -> None:
    assert validate(mcq, CATALOG, SKILLS).ok and validate(numeric, CATALOG, SKILLS).ok
    for code, bad in _faults(mcq, numeric):
        report = validate(bad, CATALOG, SKILLS)  # type: ignore[arg-type]
        assert code in report.codes(), (code, report.errors)


def test_raw_data_that_breaks_the_schema_is_l1(numeric: NumericInputSpec) -> None:
    data = numeric.model_dump(mode="json")
    data["type"] = "drag_and_drop"
    assert validate(data, CATALOG, SKILLS).codes() == {"SCHEMA_INVALID"}


def test_rule_collision_is_caught(mcq: MultipleChoiceSpec) -> None:
    # inverting the dividend of 1/2 : 1/2 gives the right answer: the tag cannot diagnose
    problem = Problem(op="div", operands=(Fraction(1, 2), Fraction(1, 2)))
    spec = mcq.model_copy(
        update={
            "problem": problem,
            "skill_ids": ("frac.mul",),
            "payload": MultipleChoicePayload(
                options=(Option(id="A", display="1/4"), Option(id="B", display="1"))
            ),
            "answer_key": MultipleChoiceAnswerKey(
                correct_id="A", option_misconception={"B": "MC_DIV_INVERT_DIVIDEND"}
            ),
            "feedback": Feedback(),
        }
    )
    assert "RULE_COLLISION" in validate(spec, CATALOG, SKILLS).codes()


@pytest.mark.parametrize(
    ("text", "value", "expected"),
    [
        ("Kết quả 3/4 nhé", Fraction(3, 4), True),
        ("13/4 khác", Fraction(3, 4), False),
        ("bằng 0,5", Fraction(1, 2), True),
        ("bằng 0.5", Fraction(1, 2), True),
        ("2 1/4 đó", Fraction(9, 4), True),
        ("Giữ nguyên mẫu số.", Fraction(1, 2), False),
    ],
)
def test_leak_search_finds_every_written_form(text: str, value: Fraction, expected: bool) -> None:
    assert leaks(text, value) is expected
