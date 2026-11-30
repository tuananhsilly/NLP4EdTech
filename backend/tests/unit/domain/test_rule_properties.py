"""Property test (M1-D11): `coincides` agrees with `apply` for every registered rule."""

from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from learning_agent.domain.rules import RULES
from learning_agent.mathx.problem import Problem

_numbers = st.builds(Fraction, st.integers(0, 40), st.integers(1, 12))


@pytest.mark.parametrize("rule_id", sorted(RULES))
@settings(max_examples=300)
@given(data=st.data())
def test_apply_and_coincides_agree(rule_id: str, data: st.DataObject) -> None:
    rule = RULES[rule_id]
    op = data.draw(st.sampled_from(sorted(rule.ops)))
    x, y = data.draw(_numbers), data.draw(_numbers)
    if op == "div" and y == 0:
        return
    problem = Problem(op=op, operands=(x, y))
    got = rule.apply(problem)
    if rule.coincides(problem):
        assert got == problem.value()
    else:
        assert got is None or got != problem.value()
