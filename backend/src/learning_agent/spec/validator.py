"""Validator of ActivitySpecs, layers 1–3 (07 §10). Layer 4 (grounding) comes with M6/M7.

    L1 schema   SCHEMA_INVALID
    L2 math     ANSWER_WRONG, OPTION_UNPARSEABLE, DISTRACTOR_EQUALS_ANSWER, DISTRACTOR_DUPLICATE,
                DISTRACTOR_RULE_MISMATCH, RULE_COLLISION, VALUE_OUT_OF_SCOPE
    L3 pedagogy HINT_LEAKS_ANSWER, FEEDBACK_LEAKS_ANSWER, HINT_ORDER, TEXT_TOO_LONG,
                SKILL_MISMATCH, DECIMAL_FORMAT

Every check recomputes from `problem`; nothing trusts the answer key. The leak check is plain
string search for the answer in all its written forms (limit: 07 §15 Q4, a hint such as
"3 cộng 2" that leads to 5 is not caught).
"""

import re
from fractions import Fraction
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from learning_agent.domain import MisconceptionCatalog, SkillGraph
from learning_agent.mathx.arith import ArithmeticParseError, parse_number_expr
from learning_agent.mathx.problem import Op
from learning_agent.spec.schema import ActivitySpec, MultipleChoiceSpec, NumericInputSpec

MAX_PROMPT_CHARS = 300
MAX_HINT_CHARS = 200
MAX_DENOMINATOR = 144
# Which operations each skill may ask for (SKILL_MISMATCH)
SKILL_OPS: dict[str, frozenset[Op]] = {
    "frac.add_sub.like_den": frozenset({"add", "sub"}),
    "frac.add_sub.unlike_den": frozenset({"add", "sub"}),
    "frac.mul": frozenset({"mul"}),
    "frac.div": frozenset({"div"}),
    "frac.mixed.ops": frozenset({"add", "sub", "mul", "div"}),
}

_SPEC_ADAPTER: TypeAdapter[ActivitySpec] = TypeAdapter(ActivitySpec)
_DOT_DECIMAL = re.compile(r"\d\.\d")


class Issue(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    message: str


class ValidationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: bool
    errors: list[Issue]

    def codes(self) -> set[str]:
        return {e.code for e in self.errors}


def validate(
    spec: ActivitySpec | dict[str, Any], catalog: MisconceptionCatalog, skills: SkillGraph
) -> ValidationReport:
    """Run L1 (when given raw data), then L2 and L3 on the parsed spec."""
    if isinstance(spec, dict):
        try:
            spec = _SPEC_ADAPTER.validate_python(spec)
        except ValidationError as exc:
            return ValidationReport(
                ok=False, errors=[Issue(code="SCHEMA_INVALID", message=str(exc))]
            )
    errors = [*_math(spec, catalog), *_pedagogy(spec, skills)]
    return ValidationReport(ok=not errors, errors=errors)


# --- L2 ----------------------------------------------------------------------------------


def _math(spec: ActivitySpec, catalog: MisconceptionCatalog) -> list[Issue]:
    issues: list[Issue] = []
    correct = spec.problem.value()
    values = [*spec.problem.operands, correct]
    if any(v < 0 or v.denominator > MAX_DENOMINATOR for v in values):
        issues.append(Issue(code="VALUE_OUT_OF_SCOPE", message=f"values {values}"))
    if isinstance(spec, NumericInputSpec):
        if spec.answer_key.value != correct:
            issues.append(
                Issue(code="ANSWER_WRONG", message=f"key {spec.answer_key.value} != {correct}")
            )
        return issues
    return issues + _options(spec, correct, catalog)


def _options(
    spec: MultipleChoiceSpec, correct: Fraction, catalog: MisconceptionCatalog
) -> list[Issue]:
    issues: list[Issue] = []
    key = spec.answer_key
    seen: dict[Fraction, str] = {}
    for option in spec.payload.options:
        try:
            value = parse_number_expr(option.display)
        except ArithmeticParseError:
            issues.append(
                Issue(code="OPTION_UNPARSEABLE", message=f"{option.id}: {option.display!r}")
            )
            continue
        if value in seen:
            issues.append(
                Issue(code="DISTRACTOR_DUPLICATE", message=f"{option.id} = {seen[value]} = {value}")
            )
        seen[value] = option.id
        if option.id == key.correct_id:
            if value != correct:
                issues.append(
                    Issue(code="ANSWER_WRONG", message=f"{option.id} = {value} != {correct}")
                )
            continue
        if value == correct:
            issues.append(Issue(code="DISTRACTOR_EQUALS_ANSWER", message=f"{option.id} = {value}"))
        mc = key.option_misconception.get(option.id)
        if mc is None:
            continue
        try:
            rule = catalog.rule_of(mc)
        except KeyError:
            issues.append(
                Issue(code="DISTRACTOR_RULE_MISMATCH", message=f"{option.id}: unknown {mc}")
            )
            continue
        if rule.coincides(spec.problem):
            issues.append(
                Issue(code="RULE_COLLISION", message=f"{mc} gives the correct answer here")
            )
        elif rule.apply(spec.problem) != value:
            issues.append(
                Issue(
                    code="DISTRACTOR_RULE_MISMATCH",
                    message=f"{option.id}: {mc} gives {rule.apply(spec.problem)}, not {value}",
                )
            )
    return issues


# --- L3 ----------------------------------------------------------------------------------


def answer_forms(value: Fraction) -> set[str]:
    """Written forms of `value` a leak check looks for: a/b, mixed, decimal with , and ."""
    forms = {f"{value.numerator}/{value.denominator}"}
    if value.denominator == 1:
        forms.add(str(value.numerator))
    elif value > 1:
        whole, rest = divmod(value.numerator, value.denominator)
        forms.add(f"{whole} {rest}/{value.denominator}")
    den = value.denominator
    while den % 2 == 0:
        den //= 2
    while den % 5 == 0:
        den //= 5
    if den == 1 and value.denominator != 1:
        text = str(float(value))
        forms.update({text, text.replace(".", ",")})
    return forms


def leaks(text: str, value: Fraction) -> bool:
    for form in answer_forms(value):
        if re.search(rf"(?<![\d/])(?<!\d[,.]){re.escape(form)}(?![\d/]|[,.]\d)", text):
            return True
    return False


def _pedagogy(spec: ActivitySpec, skills: SkillGraph) -> list[Issue]:
    issues: list[Issue] = []
    correct = spec.problem.value()
    for hint in spec.hints:
        if leaks(hint.text_vi, correct):
            issues.append(
                Issue(code="HINT_LEAKS_ANSWER", message=f"level {hint.level}: {hint.text_vi!r}")
            )
        if len(hint.text_vi) > MAX_HINT_CHARS:
            issues.append(Issue(code="TEXT_TOO_LONG", message=f"hint level {hint.level}"))
    levels = [h.level for h in spec.hints]
    if levels != sorted(set(levels)):
        issues.append(Issue(code="HINT_ORDER", message=f"levels {levels}"))
    feedback = spec.feedback
    texts = [*feedback.by_option.values(), *feedback.by_misconception.values()]
    if feedback.default:
        texts.append(feedback.default)
    if any(leaks(t, correct) for t in texts):
        issues.append(
            Issue(code="FEEDBACK_LEAKS_ANSWER", message="a feedback text names the answer")
        )
    if len(spec.prompt_vi) > MAX_PROMPT_CHARS:
        issues.append(Issue(code="TEXT_TOO_LONG", message="prompt_vi"))
    for skill_id in spec.skill_ids:
        if skill_id not in skills:
            issues.append(Issue(code="SKILL_MISMATCH", message=f"unknown skill {skill_id}"))
        elif spec.problem.op not in SKILL_OPS.get(skill_id, frozenset()):
            issues.append(
                Issue(code="SKILL_MISMATCH", message=f"{skill_id} has no {spec.problem.op}")
            )
    shown = [spec.prompt_vi, *(h.text_vi for h in spec.hints)]
    if isinstance(spec, MultipleChoiceSpec):
        shown += [o.display for o in spec.payload.options]
    if any(_DOT_DECIMAL.search(t) for t in shown):
        issues.append(Issue(code="DECIMAL_FORMAT", message="decimal point instead of comma"))
    return issues
