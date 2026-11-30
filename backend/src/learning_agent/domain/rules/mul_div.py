"""Misconception rules for multiplication and division of fractions and mixed numbers.

Limitation of the mixed-number rules: a `Problem` stores reduced `Fraction`s only, so it does not
know whether the problem was written as "2 1/3" or as "7/3". Those rules read every operand that
is greater than 1 and not a whole number as a mixed number (whole part + proper fraction part),
and return None when an operand is not of that kind.
"""

from fractions import Fraction
from math import lcm

from learning_agent.domain.rules._registry import rule
from learning_agent.mathx.problem import Problem


def _common_den_numerators(p: Problem) -> tuple[Fraction, Fraction, int] | None:
    """Numerators of both operands over their least common denominator, and that denominator.

    None unless both operands are fractions that are not whole numbers (denominator > 1).
    """
    x, y = p.operands
    if x.denominator == 1 or y.denominator == 1:
        return None
    den = lcm(x.denominator, y.denominator)
    return x * den, y * den, den


def _mixed_parts(x: Fraction) -> tuple[int, Fraction] | None:
    """(whole part, fraction part) of a value > 1 that is not a whole number, else None."""
    if x <= 1 or x.denominator == 1:
        return None
    whole = x.numerator // x.denominator
    return whole, x - whole


@rule(
    "mul_keep_common_den",
    ops={"mul"},
    # With operands a/b, c/d (both denominators > 1, so a, c >= 1) and L = lcm(b, d) >= 2, the
    # wrong answer (aL/b)(cL/d)/L = (ac/bd) * L is L times the product, and L >= 2 while ac/bd > 0.
    # Operand 0 is stored as 0/1, so the rule gives None there. Never equal to the product.
    coincides=lambda p: False,
    coincides_vi="không bao giờ (mẫu số chung luôn ≥ 2, tử số ≥ 1)",
)
def mul_keep_common_den(p: Problem) -> Fraction | None:
    """a/b × c/d -> brings both to the common denominator L, multiplies numerators, keeps L.

    As in addition: 3/5 × 1/2 -> 6/10 × 5/10 -> 30/10; with like denominators 3/5 × 4/5 -> 12/5.
    """
    parts = _common_den_numerators(p)
    if parts is None:
        return None
    num_x, num_y, den = parts
    return num_x * num_y / den


@rule(
    "div_keep_common_den",
    ops={"div"},
    # Over L = lcm(b, d) >= 2 the numerators are x*L and y*L, so the wrong answer
    # (xL : yL) / L = (x : y) / L is the quotient divided by L >= 2, and the quotient is > 0
    # (both operands >= 1/b > 0 since 0 is stored as 0/1 and gives None). Never equal.
    coincides=lambda p: False,
    coincides_vi="không bao giờ (mẫu số chung luôn ≥ 2, số bị chia khác 0)",
)
def div_keep_common_den(p: Problem) -> Fraction | None:
    """a/b : c/d -> brings both to the common denominator L, divides numerators, keeps L.

    3/4 : 1/6 -> 9/12 : 2/12 -> (9 : 2)/12 = 3/8 instead of 9/2.
    """
    parts = _common_den_numerators(p)
    if parts is None:
        return None
    num_x, num_y, den = parts
    return num_x / num_y / den


@rule(
    "div_invert_dividend",
    ops={"div"},
    # The wrong answer (1/x) * y = y/x equals x/y iff x^2 = y^2, i.e. x = y for non-negative
    # operands; x = 0 gives None (1/0), so the condition also needs x != 0.
    coincides=lambda p: p.operands[0] == p.operands[1] != 0,
    coincides_vi="số bị chia bằng số chia (khác 0)",
)
def div_invert_dividend(p: Problem) -> Fraction | None:
    """a/b : c/d -> b/a × c/d: inverts the dividend instead of the divisor."""
    x, y = p.operands
    if y == 0:
        return None  # the problem itself divides by zero
    return 1 / x * y


@rule(
    "mul_invert_second",
    ops={"mul"},
    # The wrong answer x/y equals x*y iff x(y^2 - 1) = 0, i.e. x = 0 or y = 1 (y >= 0);
    # y = 0 gives None (division by zero), so x = 0 counts only when y != 0.
    coincides=lambda p: p.operands[1] == 1 or (p.operands[0] == 0 and p.operands[1] != 0),
    coincides_vi="thừa số thứ hai bằng 1, hoặc thừa số thứ nhất bằng 0",
)
def mul_invert_second(p: Problem) -> Fraction:
    """a/b × c/d -> a/b × d/c: inverts the second factor as in division (1/2 × 1/4 -> 1/2 × 4)."""
    x, y = p.operands
    return x / y


@rule(
    "mixed_mul_parts",
    ops={"mul"},
    # With x = w1 + f1 and y = w2 + f2 (w >= 1, 0 < f < 1), the product is
    # w1w2 + w1f2 + f1w2 + f1f2, and the wrong answer w1w2 + f1f2 misses w1f2 + f1w2 > 0.
    coincides=lambda p: False,
    coincides_vi="không bao giờ (thiếu hai tích chéo w1·f2 + f1·w2 > 0)",
)
def mixed_mul_parts(p: Problem) -> Fraction | None:
    """w1 f1 × w2 f2 -> (w1 × w2) + (f1 × f2): 2 1/2 × 3 1/3 -> 6 1/6 instead of 8 1/3.

    Applies only when both operands are mixed numbers (see the module docstring).
    """
    x, y = (_mixed_parts(v) for v in p.operands)
    if x is None or y is None:
        return None
    return x[0] * y[0] + x[1] * y[1]


@rule(
    "mixed_div_parts",
    ops={"div"},
    # With x = w1 + f1 and y = w2 + f2 (all four > 0), x/y = (w1 + f1)/(w2 + f2) lies between
    # w1/w2 and f1/f2 (mediant inequality), so it is at most the larger of the two and strictly
    # below their sum w1/w2 + f1/f2, the wrong answer. Never equal.
    coincides=lambda p: False,
    coincides_vi="không bao giờ (thương luôn nhỏ hơn tổng hai thương thành phần)",
)
def mixed_div_parts(p: Problem) -> Fraction | None:
    """w1 f1 : w2 f2 -> (w1 : w2) + (f1 : f2): 4 1/2 : 2 1/4 -> 2 + 2 = 4 instead of 2.

    Applies only when both operands are mixed numbers (see the module docstring).
    """
    x, y = (_mixed_parts(v) for v in p.operands)
    if x is None or y is None:
        return None
    return Fraction(x[0], y[0]) + x[1] / y[1]
