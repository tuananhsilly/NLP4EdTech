"""Registry of misconception rules: `rule_id` -> pure functions on a `Problem` (07 §6.2, M1-D10).

A rule computes the wrong answer a misconception produces. `apply` returns None when the rule
does not apply to the problem (wrong op, unmet condition, division by zero, negative result).
`coincides` states, independently of `apply`, when the wrong method happens to give the correct
answer (M1-D11); a property test checks the two agree, and the validator (M2) uses it to drop
problems that cannot diagnose the misconception.
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from learning_agent.mathx.problem import Op, Problem

type ApplyFn = Callable[[Problem], Fraction | None]
type CoincidesFn = Callable[[Problem], bool]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    ops: frozenset[Op]
    apply_fn: ApplyFn
    coincides_fn: CoincidesFn
    coincides_vi: str  # the coincidence condition in words, for the review table

    def apply(self, problem: Problem) -> Fraction | None:
        if problem.op not in self.ops:
            return None
        try:
            value = self.apply_fn(problem)
        except ZeroDivisionError:
            return None
        return value if value is None or value >= 0 else None

    def coincides(self, problem: Problem) -> bool:
        return problem.op in self.ops and self.coincides_fn(problem)


RULES: dict[str, Rule] = {}


def rule(
    rule_id: str, *, ops: set[Op], coincides: CoincidesFn, coincides_vi: str
) -> Callable[[ApplyFn], ApplyFn]:
    """Register the decorated function as the `apply` of rule `rule_id`."""

    def register(fn: ApplyFn) -> ApplyFn:
        if rule_id in RULES:
            raise ValueError(f"rule {rule_id!r} registered twice")
        RULES[rule_id] = Rule(rule_id, frozenset(ops), fn, coincides, coincides_vi)
        return fn

    return register
