"""Templates of the M5 activity types: fraction model, number line, ordering, step by step.

Each template draws one spec from a seeded `random.Random`; `generate_more` keeps the specs the
validator accepts, on distinct prompts. No LLM (07 §5.2 rule 1).
"""

import random
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from typing import Literal

from learning_agent.domain import MisconceptionCatalog, SkillGraph
from learning_agent.mathx.problem import Op, Problem
from learning_agent.spec.schema import (
    ActivitySpec,
    Feedback,
    FractionModelAnswerKey,
    FractionModelPayload,
    FractionModelSpec,
    Hint,
    NumberLineAnswerKey,
    NumberLinePayload,
    NumberLineSpec,
    Option,
    OrderingAnswerKey,
    OrderingPayload,
    OrderingSpec,
    Provenance,
    Step,
    StepByStepAnswerKey,
    StepByStepPayload,
    StepByStepSpec,
)
from learning_agent.spec.templates import DEFAULT_FEEDBACK_VI, SYMBOL, display
from learning_agent.spec.validator import validate

type MakeFn = Callable[[random.Random, str, MisconceptionCatalog], ActivitySpec | None]


@dataclass(frozen=True)
class MoreTemplate:
    template_id: str
    skill_id: str
    difficulty: int
    make: MakeFn


def _hints(*texts: str) -> tuple[Hint, ...]:
    return tuple(Hint(level=i + 1, text_vi=t) for i, t in enumerate(texts))


def _prov(template_id: str) -> Provenance:
    return Provenance(generator="template", template_id=template_id)


def _raw(num: int, den: int) -> str:
    """A fraction as written in the prompt, not reduced ("2/4" stays "2/4")."""
    return f"{num}/{den}"


# --- fraction model ----------------------------------------------------------------------


def _shade(rng: random.Random, spec_id: str, _: MisconceptionCatalog) -> ActivitySpec:
    parts = rng.randint(2, 10)
    num = rng.randint(1, parts - 1)
    return FractionModelSpec(
        spec_version="0.1",
        id=spec_id,
        type="fraction_model",
        skill_ids=("frac.concept",),
        difficulty=1,
        prompt_vi=(
            "Hình được chia thành các phần bằng nhau. "
            f"Tô màu để biểu diễn phân số {_raw(num, parts)}."
        ),
        hints=_hints(
            "Mẫu số cho biết hình được chia thành mấy phần bằng nhau.",
            "Tử số cho biết em cần tô mấy phần.",
        ),
        payload=FractionModelPayload(shape=rng.choice(["circle", "rect"]), parts=parts),
        answer_key=FractionModelAnswerKey(value=Fraction(num, parts)),
        feedback=Feedback(default="Chưa đúng. Em đếm lại số phần cần tô theo tử số nhé."),
        provenance=_prov("t.fm.shade"),
    )


def _shade_equivalent(rng: random.Random, spec_id: str, _: MisconceptionCatalog) -> ActivitySpec:
    den = rng.randint(2, 4)
    num = rng.randint(1, den - 1)
    k = rng.randint(2, 3)
    return FractionModelSpec(
        spec_version="0.1",
        id=spec_id,
        type="fraction_model",
        skill_ids=("frac.equivalent",),
        difficulty=2,
        prompt_vi=(
            f"Hình được chia thành {den * k} phần bằng nhau. "
            f"Tô màu để phần được tô bằng {_raw(num, den)} hình."
        ),
        hints=_hints(
            "Hai phân số bằng nhau khi cùng nhân tử số và mẫu số với một số.",
            "Tìm phân số có mẫu số bằng số phần của hình và bằng phân số đề cho.",
        ),
        payload=FractionModelPayload(shape=rng.choice(["circle", "rect"]), parts=den * k),
        answer_key=FractionModelAnswerKey(value=Fraction(num, den)),
        feedback=Feedback(default="Chưa đúng. Em thử nhân cả tử số và mẫu số với cùng một số."),
        provenance=_prov("t.fm.equivalent"),
    )


# --- number line -------------------------------------------------------------------------


def _place_proper(rng: random.Random, spec_id: str, _: MisconceptionCatalog) -> ActivitySpec:
    den = rng.randint(2, 8)
    num = rng.randint(1, den - 1)
    return NumberLineSpec(
        spec_version="0.1",
        id=spec_id,
        type="number_line",
        skill_ids=("frac.concept",),
        difficulty=1,
        prompt_vi=f"Đặt điểm biểu diễn phân số {_raw(num, den)} trên trục số.",
        hints=_hints(
            "Đoạn từ 0 đến 1 được chia thành các phần bằng nhau theo mẫu số.",
            "Đếm từ 0 sang phải số vạch bằng tử số.",
        ),
        payload=NumberLinePayload(start=Fraction(0), end=Fraction(1), ticks_per_unit=den),
        answer_key=NumberLineAnswerKey(value=Fraction(num, den)),
        feedback=Feedback(default="Chưa đúng. Em đếm lại số vạch từ 0 nhé."),
        provenance=_prov("t.nl.proper"),
    )


def _place_mixed(rng: random.Random, spec_id: str, _: MisconceptionCatalog) -> ActivitySpec:
    den = rng.randint(2, 6)
    whole = rng.randint(1, 2)
    num = rng.randint(1, den - 1)
    value = whole + Fraction(num, den)
    shown = f"{whole} {_raw(num, den)}"
    if rng.random() < 0.5:  # half of them as an improper fraction
        shown = _raw(whole * den + num, den)
    return NumberLineSpec(
        spec_version="0.1",
        id=spec_id,
        type="number_line",
        skill_ids=("frac.mixed",),
        difficulty=2,
        prompt_vi=f"Đặt điểm biểu diễn số {shown} trên trục số.",
        hints=_hints(
            "Mỗi đơn vị trên trục số được chia thành các phần bằng nhau theo mẫu số.",
            "Phần nguyên cho biết điểm nằm sau số tự nhiên nào; "
            "phần phân số cho biết đi thêm mấy vạch.",
        ),
        payload=NumberLinePayload(start=Fraction(0), end=Fraction(3), ticks_per_unit=den),
        answer_key=NumberLineAnswerKey(value=value),
        feedback=Feedback(default="Chưa đúng. Em tìm phần nguyên trước, rồi đếm thêm số vạch."),
        provenance=_prov("t.nl.mixed"),
    )


# --- ordering ----------------------------------------------------------------------------


def _order(rng: random.Random, spec_id: str, _: MisconceptionCatalog) -> ActivitySpec | None:
    size = rng.randint(3, 4)
    kind = rng.choice(["same_den", "same_num", "mixed"])
    fracs: list[tuple[int, int]] = []
    if kind == "same_den":
        den = rng.randint(5, 12)
        fracs = [(n, den) for n in rng.sample(range(1, den), size)]
    elif kind == "same_num":
        num = rng.randint(1, 3)
        fracs = [(num, d) for d in rng.sample(range(num + 1, 12), size)]
    else:
        for _i in range(size):
            den = rng.randint(2, 10)
            fracs.append((rng.randint(1, den - 1), den))
    values = [Fraction(n, d) for n, d in fracs]
    if len(set(values)) != size:
        return None
    direction: Literal["asc", "desc"] = "asc" if rng.random() < 0.5 else "desc"
    items = tuple(Option(id="ABCD"[i], display=_raw(n, d)) for i, (n, d) in enumerate(fracs))
    order = sorted(
        (i.id for i in items), key=lambda x: values["ABCD".index(x)], reverse=direction == "desc"
    )
    word = "bé đến lớn" if direction == "asc" else "lớn đến bé"
    return OrderingSpec(
        spec_version="0.1",
        id=spec_id,
        type="ordering",
        skill_ids=("frac.compare",),
        difficulty=2,
        prompt_vi=f"Sắp xếp các phân số theo thứ tự từ {word}.",
        hints=_hints(
            "Cùng mẫu số: phân số nào có tử số lớn hơn thì lớn hơn. "
            "Cùng tử số: phân số nào có mẫu số lớn hơn thì bé hơn.",
            "Khác cả tử và mẫu: quy đồng mẫu số rồi so sánh tử số.",
        ),
        payload=OrderingPayload(items=items, direction=direction),
        answer_key=OrderingAnswerKey(order=tuple(order)),
        feedback=Feedback(default="Chưa đúng. Em so sánh từng cặp phân số theo gợi ý nhé."),
        provenance=_prov("t.order"),
    )


# --- step by step ------------------------------------------------------------------------


def _rewrite(x: Fraction) -> str:
    return f"Viết {display(x, 'fraction')} thành phân số có mẫu số chung đó. Tử số mới là?"


def _steps(op: Op) -> MakeFn:
    def make(
        rng: random.Random, spec_id: str, catalog: MisconceptionCatalog
    ) -> ActivitySpec | None:
        a = Fraction(rng.randint(1, 5), rng.randint(2, 8))
        b = Fraction(rng.randint(1, 5), rng.randint(2, 8))
        if a >= 1 or b >= 1 or a.denominator == b.denominator or a == b:
            return None
        if op == "sub" and a < b:
            a, b = b, a
        common = lcm(a.denominator, b.denominator)
        problem = Problem(op=op, operands=(a, b))
        word = "cộng" if op == "add" else "trừ"
        text = f"{display(a, 'fraction')} {SYMBOL[op]} {display(b, 'fraction')}"
        mcs = [m.id for m in catalog.for_skills(("frac.add_sub.unlike_den",))]
        return StepByStepSpec(
            spec_version="0.1",
            id=spec_id,
            type="step_by_step",
            skill_ids=("frac.add_sub.unlike_den",),
            difficulty=3,
            prompt_vi=f"Tính {text} theo từng bước.",
            problem=problem,
            hints=_hints(
                "Mẫu số chung nhỏ nhất là số nhỏ nhất chia hết cho cả hai mẫu số.",
                "Tử số mới bằng tử số cũ nhân với số lần mẫu số được nhân lên.",
            ),
            payload=StepByStepPayload(
                steps=(
                    Step(
                        prompt_vi=(
                            f"Mẫu số chung nhỏ nhất của {a.denominator} và {b.denominator} là?"
                        ),
                        expected_form="integer",
                    ),
                    Step(
                        prompt_vi=_rewrite(a),
                        expected_form="integer",
                    ),
                    Step(
                        prompt_vi=_rewrite(b),
                        expected_form="integer",
                    ),
                    Step(
                        prompt_vi=(
                            f"{word.capitalize()} hai tử số mới, giữ mẫu số chung, rồi rút gọn. "
                            "Kết quả (phân số tối giản) là?"
                        ),
                        expected_form="fraction",
                    ),
                )
            ),
            answer_key=StepByStepAnswerKey(
                steps=(
                    Fraction(common),
                    a * common,
                    b * common,
                    problem.value(),
                )
            ),
            feedback=Feedback(
                by_misconception={m: catalog.get(m).remediation_vi for m in mcs},
                default=DEFAULT_FEEDBACK_VI,
            ),
            provenance=_prov(f"t.steps.{op}"),
        )

    return make


MORE_TEMPLATES: tuple[MoreTemplate, ...] = (
    MoreTemplate("t.fm.shade", "frac.concept", 1, _shade),
    MoreTemplate("t.nl.proper", "frac.concept", 1, _place_proper),
    MoreTemplate("t.fm.equivalent", "frac.equivalent", 2, _shade_equivalent),
    MoreTemplate("t.order", "frac.compare", 2, _order),
    MoreTemplate("t.nl.mixed", "frac.mixed", 2, _place_mixed),
    MoreTemplate("t.steps.add", "frac.add_sub.unlike_den", 3, _steps("add")),
    MoreTemplate("t.steps.sub", "frac.add_sub.unlike_den", 3, _steps("sub")),
)


def generate_more(
    template: MoreTemplate,
    catalog: MisconceptionCatalog,
    skills: SkillGraph,
    rng: random.Random,
    count: int,
) -> list[ActivitySpec]:
    """Up to `count` valid specs with distinct prompts; ids `<template>.NNN`."""
    out: list[ActivitySpec] = []
    seen: set[str] = set()
    for _ in range(count * 100):
        if len(out) >= count:
            break
        spec = template.make(rng, f"{template.template_id}.{len(out):03d}", catalog)
        if spec is None or spec.prompt_vi + str(spec.payload) in seen:
            continue
        if validate(spec, catalog, skills).ok:
            seen.add(spec.prompt_vi + str(spec.payload))
            out.append(spec)
    return out
