"""Markdown review table of the misconception catalog for pedagogical review (M1-D15).

`python -m learning_agent.domain.review [--out FILE]` prints the table, or writes it to FILE.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from learning_agent.domain.misconceptions import (
    DEFAULT_MISCONCEPTIONS,
    Misconception,
    MisconceptionCatalog,
    load_misconceptions,
)
from learning_agent.domain.skills import DEFAULT_SKILLS, SkillGraph, load_skills
from learning_agent.mathx.problem import parse_problem

_INTRO = """\
Cách đọc: mỗi misconception có một mục chi tiết gồm mô tả, cách khắc phục, nguồn, ví dụ \
(bài, đáp án sai do quy tắc tính ra, đáp án đúng) và các ca đáp án sai trùng đáp án đúng.

Giới hạn đã biết: `Problem` chỉ lưu giá trị `Fraction`, không lưu cách viết của đề. \
Vì vậy quy tắc cho hỗn số tách mọi giá trị lớn hơn 1 thành phần nguyên cộng phần phân số, \
bất kể đề viết dạng nào."""


def _cell(text: str) -> str:
    """Make `text` safe inside one table cell."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_review(catalog: MisconceptionCatalog, skills: SkillGraph) -> str:
    """Render the whole catalog as Vietnamese markdown."""
    lines = ["# Bảng duyệt danh mục misconception", "", _INTRO, ""]
    lines += ["## Tóm tắt", "", "| ID | Kỹ năng | Mô tả |", "|---|---|---|"]
    for m in catalog:
        names = "; ".join(skills.get(s).name_vi for s in m.skill_ids)
        lines.append(f"| {_cell(m.id)} | {_cell(names)} | {_cell(m.description_vi)} |")
    for m in catalog:
        lines += _detail(m, catalog, skills)
    return "\n".join(lines) + "\n"


def _detail(m: Misconception, catalog: MisconceptionCatalog, skills: SkillGraph) -> list[str]:
    rule = catalog.rule_of(m.id)
    lines = ["", f"## {m.id}", ""]
    lines.append(f"- Kỹ năng: {'; '.join(skills.get(s).name_vi for s in m.skill_ids)}")
    lines.append(f"- Mô tả: {m.description_vi.strip()}")
    lines.append(f"- Cách khắc phục: {m.remediation_vi.strip()}")
    if m.sources:
        lines.append("- Nguồn: " + "; ".join(f"{s.id} ({s.cite})" for s in m.sources))
    else:
        lines.append("- Nguồn: (chưa có)")
    lines += ["", "Ví dụ:", "", "| Bài | Đáp án sai | Đáp án đúng |", "|---|---|---|"]
    for e in m.examples:
        correct = parse_problem(e.problem).value()
        lines.append(f"| {_cell(e.problem)} | {_cell(e.wrong_answer)} | {correct} |")
    if not m.examples:
        lines.append("| (chưa có) |  |  |")
    lines += ["", f"Ca trùng đáp án đúng: {rule.coincides_vi.strip()}"]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Xuất bảng duyệt danh mục misconception.")
    parser.add_argument("--out", type=Path, help="ghi ra file thay vì stdout")
    args = parser.parse_args(argv)
    skills = load_skills(DEFAULT_SKILLS)
    text = render_review(load_misconceptions(DEFAULT_MISCONCEPTIONS, skills), skills)
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
