"""Activity templates (M2, demo slice): random fraction problems turned into ActivitySpecs.

One template = one skill + one operation + a way to draw operands. Each template makes both a
multiple-choice spec (distractors computed by the misconception rules of M1) and a numeric
input spec. Generation is deterministic for a given seed. No LLM (07 §5.2 rule 1).

`Problem` stores reduced `Fraction`s, so the written form of an operand is its lowest terms:
"like denominator" templates therefore draw numerators coprime with the denominator.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import gcd

from learning_agent.domain import MisconceptionCatalog, SkillGraph
from learning_agent.mathx.numbers import NumberForm
from learning_agent.mathx.parse import format_answer
from learning_agent.mathx.problem import Op, Problem
from learning_agent.spec.schema import (
    Feedback,
    Hint,
    MultipleChoiceAnswerKey,
    MultipleChoicePayload,
    MultipleChoiceSpec,
    NumericInputAnswerKey,
    NumericInputPayload,
    NumericInputSpec,
    Option,
    Provenance,
)
from learning_agent.spec.validator import MAX_DENOMINATOR, validate

type Operands = tuple[Fraction, Fraction]
type DrawFn = Callable[[random.Random], Operands | None]

SYMBOL: dict[Op, str] = {"add": "+", "sub": "−", "mul": "×", "div": ":"}
OPTION_IDS = "ABCD"
DEFAULT_FEEDBACK_VI = "Chưa đúng. Em xem lại cách làm theo gợi ý nhé."


@dataclass(frozen=True)
class Template:
    template_id: str
    skill_id: str
    op: Op
    difficulty: int
    expected_form: NumberForm  # "fraction", or "mixed" for mixed-number skills
    draw: DrawFn  # None = this draw is rejected, try again
    hints_vi: tuple[str, ...]


def display(value: Fraction, form: NumberForm) -> str:
    """How a value is shown to the student: whole numbers as "3", others in `form`."""
    if value.denominator == 1:
        return format_answer(value, "integer")
    if form == "mixed" and value < 1:
        return format_answer(value, "fraction")
    return format_answer(value, form)


def problem_text(problem: Problem, form: NumberForm) -> str:
    a, b = problem.operands
    return f"{display(a, form)} {SYMBOL[problem.op]} {display(b, form)}"


# --- operand draws -----------------------------------------------------------------------


def _proper(rng: random.Random, lo: int, hi: int) -> Fraction:
    den = rng.randint(lo, hi)
    return Fraction(rng.randint(1, den - 1), den)


def _ordered(op: Op, a: Fraction, b: Fraction) -> Operands | None:
    """Subtraction keeps a strictly positive result (M1-D1); equal operands are redrawn."""
    if op == "sub":
        if a == b:
            return None
        return (a, b) if a > b else (b, a)
    return (a, b)


def _like_den(op: Op) -> DrawFn:
    def draw(rng: random.Random) -> Operands | None:
        den = rng.randint(3, 12)
        nums = [n for n in range(1, den) if gcd(n, den) == 1]
        if len(nums) < 2:
            return None
        a, b = rng.sample(nums, 2)
        return _ordered(op, Fraction(a, den), Fraction(b, den))

    return draw


def _unlike_den(op: Op) -> DrawFn:
    def draw(rng: random.Random) -> Operands | None:
        a, b = _proper(rng, 2, 10), _proper(rng, 2, 10)
        if a.denominator == b.denominator:
            return None
        return _ordered(op, a, b)

    return draw


def _proper_pair(rng: random.Random) -> Operands | None:
    a, b = _proper(rng, 2, 10), _proper(rng, 2, 10)
    return None if a == b else (a, b)


def _mixed_value(rng: random.Random) -> Fraction:
    return rng.randint(1, 3) + _proper(rng, 2, 8)


def _mixed(op: Op) -> DrawFn:
    def draw(rng: random.Random) -> Operands | None:
        a, b = _mixed_value(rng), _mixed_value(rng)
        if op in ("add", "sub") and a.denominator == b.denominator:
            return None  # keep the mixed templates about unlike denominators
        return _ordered(op, a, b)

    return draw


_H_LIKE = (
    "Hai phân số có cùng mẫu số: em giữ nguyên mẫu số.",
    "Chỉ cộng (hoặc trừ) các tử số với nhau, rồi rút gọn nếu được.",
)
_H_UNLIKE = (
    "Hai mẫu số khác nhau: em cần quy đồng mẫu số trước.",
    "Đổi hai phân số về cùng mẫu số chung, rồi cộng (hoặc trừ) các tử số và giữ mẫu số chung.",
)
_H_MUL = (
    "Nhân tử số với tử số, mẫu số với mẫu số.",
    "Không cần quy đồng khi nhân. Nhớ rút gọn kết quả.",
)
_H_DIV = (
    "Chia cho một phân số là nhân với phân số đảo ngược của nó.",
    "Giữ nguyên phân số thứ nhất, đảo ngược phân số thứ hai rồi nhân.",
)
_H_MIXED = (
    "Đổi các hỗn số thành phân số trước khi tính.",
    "Tính với hai phân số vừa đổi, rồi đổi kết quả về hỗn số.",
)

TEMPLATES: tuple[Template, ...] = (
    Template(
        "t.like.add", "frac.add_sub.like_den", "add", 1, "fraction", _like_den("add"), _H_LIKE
    ),
    Template(
        "t.like.sub", "frac.add_sub.like_den", "sub", 1, "fraction", _like_den("sub"), _H_LIKE
    ),
    Template(
        "t.unlike.add",
        "frac.add_sub.unlike_den",
        "add",
        2,
        "fraction",
        _unlike_den("add"),
        _H_UNLIKE,
    ),
    Template(
        "t.unlike.sub",
        "frac.add_sub.unlike_den",
        "sub",
        2,
        "fraction",
        _unlike_den("sub"),
        _H_UNLIKE,
    ),
    Template("t.mul", "frac.mul", "mul", 2, "fraction", _proper_pair, _H_MUL),
    Template("t.div", "frac.div", "div", 3, "fraction", _proper_pair, _H_DIV),
    Template("t.mixed.add", "frac.mixed.ops", "add", 4, "mixed", _mixed("add"), _H_MIXED),
    Template("t.mixed.sub", "frac.mixed.ops", "sub", 4, "mixed", _mixed("sub"), _H_MIXED),
    Template("t.mixed.mul", "frac.mixed.ops", "mul", 4, "mixed", _mixed("mul"), _H_MIXED),
    Template("t.mixed.div", "frac.mixed.ops", "div", 4, "mixed", _mixed("div"), _H_MIXED),
)


# --- spec builders -----------------------------------------------------------------------


def rule_distractors(
    problem: Problem, skill_ids: tuple[str, ...], catalog: MisconceptionCatalog
) -> dict[Fraction, str]:
    """Wrong values the misconceptions of `skill_ids` give on `problem` -> misconception id.

    Skips rules that do not apply, that coincide with the correct answer (M1-D11), and keeps
    the first misconception (file order) when two rules give the same value.
    """
    correct = problem.value()
    found: dict[Fraction, str] = {}
    for m in catalog.for_skills(skill_ids):
        rule = catalog.rule_of(m.id)
        if rule.coincides(problem):
            continue
        value = rule.apply(problem)
        if value is None or value == correct or value in found:
            continue
        found[value] = m.id
    return found


def _fillers(correct: Fraction) -> list[Fraction]:
    """Plausible wrong values without a misconception, used when rules give too few."""
    step = Fraction(1, correct.denominator)
    return [v for v in (correct + step, correct * 2, correct + 1, correct - step) if v > 0]


def _hints(template: Template) -> tuple[Hint, ...]:
    return tuple(Hint(level=i + 1, text_vi=t) for i, t in enumerate(template.hints_vi))


def _feedback(
    misconception_ids: list[str], catalog: MisconceptionCatalog, by_option: dict[str, str]
) -> Feedback:
    return Feedback(
        by_option=by_option,
        by_misconception={m: catalog.get(m).remediation_vi for m in misconception_ids},
        default=DEFAULT_FEEDBACK_VI,
    )


def make_multiple_choice(
    template: Template,
    problem: Problem,
    spec_id: str,
    catalog: MisconceptionCatalog,
    rng: random.Random,
) -> MultipleChoiceSpec | None:
    """None when no misconception rule gives a diagnostic distractor on this problem."""
    skill_ids = (template.skill_id,)
    correct = problem.value()
    by_rule = rule_distractors(problem, skill_ids, catalog)
    if not by_rule:
        return None
    wrong: list[tuple[Fraction, str | None]] = [(v, m) for v, m in list(by_rule.items())[:3]]
    for value in _fillers(correct):
        if len(wrong) == 3:
            break
        if value != correct and all(value != w for w, _ in wrong):
            wrong.append((value, None))
    values: list[tuple[Fraction, str | None]] = [(correct, None), *wrong]
    rng.shuffle(values)
    options: list[Option] = []
    option_mc: dict[str, str] = {}
    correct_id = ""
    for option_id, (value, mc) in zip(OPTION_IDS, values, strict=False):
        options.append(Option(id=option_id, display=display(value, template.expected_form)))
        if value == correct:
            correct_id = option_id
        elif mc is not None:
            option_mc[option_id] = mc
    by_option = {o: catalog.get(m).remediation_vi for o, m in option_mc.items()}
    return MultipleChoiceSpec(
        spec_version="0.1",
        id=spec_id,
        type="multiple_choice",
        skill_ids=skill_ids,
        difficulty=template.difficulty,
        prompt_vi=f"Chọn kết quả đúng: {problem_text(problem, template.expected_form)} = ?",
        problem=problem,
        hints=_hints(template),
        payload=MultipleChoicePayload(options=tuple(options)),
        answer_key=MultipleChoiceAnswerKey(correct_id=correct_id, option_misconception=option_mc),
        feedback=_feedback(list(option_mc.values()), catalog, by_option),
        provenance=Provenance(generator="template", template_id=template.template_id),
    )


def make_numeric_input(
    template: Template, problem: Problem, spec_id: str, catalog: MisconceptionCatalog
) -> NumericInputSpec:
    form = template.expected_form
    form_vi = "hỗn số (nếu kết quả lớn hơn 1)" if form == "mixed" else "phân số tối giản"
    mcs = list(rule_distractors(problem, (template.skill_id,), catalog).values())
    return NumericInputSpec(
        spec_version="0.1",
        id=spec_id,
        type="numeric_input",
        skill_ids=(template.skill_id,),
        difficulty=template.difficulty,
        prompt_vi=f"Tính và viết kết quả dưới dạng {form_vi}: {problem_text(problem, form)} = ?",
        problem=problem,
        hints=_hints(template),
        payload=NumericInputPayload(expected_form=form, accept_unsimplified=False),
        answer_key=NumericInputAnswerKey(value=problem.value()),
        feedback=_feedback(mcs, catalog, {}),
        provenance=Provenance(generator="template", template_id=template.template_id),
    )


def generate(
    template: Template,
    catalog: MisconceptionCatalog,
    skills: SkillGraph,
    rng: random.Random,
    count: int,
) -> tuple[list[MultipleChoiceSpec], list[NumericInputSpec]]:
    """`count` specs of each type, on distinct problems; ids `<template>.mc.NNN` / `.ni.NNN`.

    A spec the validator rejects is dropped (07 §10: a template draw is cheap to redo), e.g.
    when a generic remediation text happens to contain the answer's number.
    """
    mcqs: list[MultipleChoiceSpec] = []
    numerics: list[NumericInputSpec] = []
    seen: set[Operands] = set()
    for _ in range(count * 200):
        if len(mcqs) >= count and len(numerics) >= count:
            break
        operands = template.draw(rng)
        if operands is None or operands in seen:
            continue
        problem = Problem(op=template.op, operands=operands)
        value = problem.value()
        if value <= 0 or value.denominator > MAX_DENOMINATOR:
            continue
        seen.add(operands)
        if len(mcqs) < count:
            mcq = make_multiple_choice(
                template, problem, f"{template.template_id}.mc.{len(mcqs):03d}", catalog, rng
            )
            if mcq is not None and validate(mcq, catalog, skills).ok:
                mcqs.append(mcq)
                continue
        if len(numerics) < count:
            numeric = make_numeric_input(
                template, problem, f"{template.template_id}.ni.{len(numerics):03d}", catalog
            )
            if validate(numeric, catalog, skills).ok:
                numerics.append(numeric)
    return mcqs, numerics
