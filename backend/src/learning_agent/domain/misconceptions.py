"""Misconception catalog: data from misconceptions.yaml joined to rules in code (07 §6.2, M1-D9).

Each entry names a rule (`rule_id`) that computes the wrong answer the misconception produces.
The catalog is validated once on load, so an instance is known to be consistent with the
skill graph and the rule registry, and every example is known to match its rule.
"""

from collections.abc import Iterable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from learning_agent.domain._loading import CurriculumError, load_yaml_model
from learning_agent.domain.rules import RULES, Rule
from learning_agent.domain.skills import SkillGraph, SkillId
from learning_agent.mathx.parse import AnswerParseError, parse_answer
from learning_agent.mathx.problem import Problem, parse_problem

DEFAULT_MISCONCEPTIONS = (
    Path(__file__).resolve().parents[4] / "data" / "curriculum" / "misconceptions.yaml"
)

MisconceptionId = Annotated[str, Field(pattern=r"^MC_[A-Z0-9_]+$")]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceRef(_Frozen):
    id: str = Field(pattern=r"^S\d+[a-z]?$")  # id in docs/research/sources.md
    cite: str = Field(min_length=1)  # short citation, since the public repo has no docs/


class Example(_Frozen):
    problem: str  # "a op b", e.g. "1/2 + 1/3"
    wrong_answer: str  # as a student would type it, e.g. "2/5"


class Misconception(_Frozen):
    id: MisconceptionId
    rule_id: str = Field(min_length=1)
    skill_ids: tuple[SkillId, ...] = Field(min_length=1)
    description_vi: str = Field(min_length=1)
    remediation_vi: str = Field(min_length=1)
    sources: tuple[SourceRef, ...] = ()
    examples: tuple[Example, ...] = ()


class _MisconceptionsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    misconceptions: list[Misconception]


class MisconceptionCatalog:
    """Validated, read-only catalog. Iteration order follows the file order."""

    def __init__(self, misconceptions: Iterable[Misconception], skills: SkillGraph) -> None:
        self._items: dict[str, Misconception] = {}
        for m in misconceptions:
            self._items[m.id] = m
            unknown = [s for s in m.skill_ids if s not in skills]
            if unknown:
                raise CurriculumError(f"{m.id}: unknown skills {unknown}")
            if m.rule_id not in RULES:
                raise CurriculumError(f"{m.id}: rule {m.rule_id!r} is not registered")
            for example in m.examples:
                _check_example(m, RULES[m.rule_id], example)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Misconception]:
        return iter(self._items.values())

    def get(self, misconception_id: str) -> Misconception:
        return self._items[misconception_id]

    def rule_of(self, misconception_id: str) -> Rule:
        return RULES[self._items[misconception_id].rule_id]

    def for_skills(self, skill_ids: Iterable[str]) -> list[Misconception]:
        wanted = set(skill_ids)
        return [m for m in self._items.values() if wanted.intersection(m.skill_ids)]

    def matching(self, problem: Problem, value: Fraction, skill_ids: Iterable[str]) -> list[str]:
        """Ids of the misconceptions of `skill_ids` whose rule gives `value` for `problem`.

        All of them, in file order, when several rules give the same value (07 §9.1).
        """
        return [
            m.id for m in self.for_skills(skill_ids) if self.rule_of(m.id).apply(problem) == value
        ]


def _check_example(m: Misconception, r: Rule, example: Example) -> None:
    where = f"{m.id}: example {example.problem!r} -> {example.wrong_answer!r}"
    try:
        problem = parse_problem(example.problem)
        wrong = parse_answer(example.wrong_answer).value
    except (ValueError, AnswerParseError) as exc:
        raise CurriculumError(f"{where}: {exc}") from exc
    if problem.op not in r.ops:
        raise CurriculumError(f"{where}: rule {r.rule_id!r} does not apply to {problem.op!r}")
    got = r.apply(problem)
    if got != wrong:
        raise CurriculumError(f"{where}: rule {r.rule_id!r} gives {got}")


def load_misconceptions(path: Path, skills: SkillGraph) -> MisconceptionCatalog:
    return MisconceptionCatalog(load_yaml_model(path, _MisconceptionsFile).misconceptions, skills)
