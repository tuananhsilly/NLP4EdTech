"""Misconception rules for addition and subtraction of fractions."""

from fractions import Fraction

from learning_agent.domain.rules._registry import rule
from learning_agent.mathx.problem import Problem


@rule(
    "add_num_and_den",
    ops={"add"},
    # The mediant (a+c)/(b+d) lies between a/b and c/d, so for non-negative operands it is
    # at most the larger one and below the sum unless both operands are 0.
    coincides=lambda p: p.operands[0] == 0 and p.operands[1] == 0,
    coincides_vi="cả hai toán hạng bằng 0",
)
def add_num_and_den(p: Problem) -> Fraction:
    """a/b + c/d -> (a+c)/(b+d): adds numerators and denominators, as with whole numbers."""
    x, y = p.operands
    return Fraction(x.numerator + y.numerator, x.denominator + y.denominator)
