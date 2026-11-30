"""Misconception rules for addition and subtraction of fractions.

Notation in the comments: the problem is x op y with x = a/b and y = c/d in lowest terms
(a, c >= 0; b, d >= 1), since `Problem` stores reduced `Fraction`s.

Limitation: a `Problem` does not record how the operands were written. Rules on mixed numbers
split an operand into its whole part and its proper fractional part (7/4 -> 1 and 3/4), even if
the exercise showed 7/4; rules on fractions see 2/4 as 1/2.
"""

from fractions import Fraction

from learning_agent.domain.rules._registry import rule
from learning_agent.mathx.problem import Problem


def _parts(x: Fraction) -> tuple[int, Fraction]:
    """Whole part and proper fractional part of a non-negative number: 13/4 -> (3, 1/4)."""
    whole = x.numerator // x.denominator
    return whole, x - whole


def _sign(p: Problem) -> int:
    return 1 if p.op == "add" else -1


def _non_negative(p: Problem) -> bool:
    """The correct answer is >= 0, so a coinciding rule result is not dropped as negative."""
    return p.value() >= 0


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


@rule(
    "sub_num_and_den",
    ops={"sub"},
    # Applies only when a >= c and b > d. Then (a-c)/(b-d) = a/b - c/d
    # <=> (a-c)bd = (ad-cb)(b-d) <=> (a-c)d^2 + c(b-d)^2 = 0. Both terms are >= 0, so this
    # needs a = c and c = 0, i.e. x = y = 0; but then b = d = 1, which contradicts b > d.
    coincides=lambda p: False,
    coincides_vi="không bao giờ trùng đáp án đúng",
)
def sub_num_and_den(p: Problem) -> Fraction | None:
    """a/b - c/d -> (a-c)/(b-d): subtracts numerators and denominators, as with whole numbers.

    None unless both differences are whole-number subtractions a student can do (a >= c, b > d).
    """
    x, y = p.operands
    a, b, c, d = x.numerator, x.denominator, y.numerator, y.denominator
    if a < c or b <= d:
        return None
    return Fraction(a - c, b - d)


def _smaller_den_numerator(p: Problem) -> int:
    x, y = p.operands
    return x.numerator if x.denominator < y.denominator else y.numerator


@rule(
    "add_sub_num_keep_larger_den",
    ops={"add", "sub"},
    # Say d >= b (the case b > d is symmetric). (a +- c)/d = a/b +- c/d <=> a/d = a/b
    # <=> a = 0 or b = d. So the rule coincides when the denominators are equal, or when the
    # operand with the smaller denominator is 0.
    coincides=lambda p: (
        _non_negative(p)
        and (
            p.operands[0].denominator == p.operands[1].denominator or _smaller_den_numerator(p) == 0
        )
    ),
    coincides_vi="hai mẫu số bằng nhau, hoặc toán hạng có mẫu số nhỏ hơn bằng 0",
)
def add_sub_num_keep_larger_den(p: Problem) -> Fraction:
    """a/b +- c/d -> (a +- c)/max(b, d): operates on numerators, keeps one denominator."""
    x, y = p.operands
    return Fraction(x.numerator + _sign(p) * y.numerator, max(x.denominator, y.denominator))


@rule(
    "add_sub_num_mul_den",
    ops={"add", "sub"},
    # a/b +- c/d = (ad +- cb)/(bd) has the same denominator as the rule's (a +- c)/(bd), so they
    # are equal iff a +- c = ad +- cb, i.e. a(d-1) +- c(b-1) = 0.
    coincides=lambda p: (
        _non_negative(p)
        and p.operands[0].numerator * (p.operands[1].denominator - 1)
        + _sign(p) * p.operands[1].numerator * (p.operands[0].denominator - 1)
        == 0
    ),
    coincides_vi="a(d−1) ± c(b−1) = 0 với a/b ± c/d (vd mẫu số bằng 1, hoặc 3/4 − 1/2)",
)
def add_sub_num_mul_den(p: Problem) -> Fraction:
    """a/b +- c/d -> (a +- c)/(bd): operates on numerators, multiplies the denominators."""
    x, y = p.operands
    return Fraction(x.numerator + _sign(p) * y.numerator, x.denominator * y.denominator)


def _no_borrow(p: Problem) -> bool:
    """The minuend's fractional part is >= the subtrahend's, so no borrowing is needed."""
    return _parts(p.operands[0])[1] >= _parts(p.operands[1])[1]


@rule(
    "mixed_sub_smaller_from_larger",
    ops={"sub"},
    # With x = W1 + f1, y = W2 + f2 (0 <= f < 1) the rule gives (W1-W2) + |f1-f2| and the
    # answer is (W1-W2) + (f1-f2). Equal iff |f1-f2| = f1-f2 iff f1 >= f2 (no borrowing).
    coincides=lambda p: _non_negative(p) and _no_borrow(p),
    coincides_vi="không cần mượn: phần phân số của số bị trừ không nhỏ hơn của số trừ",
)
def mixed_sub_smaller_from_larger(p: Problem) -> Fraction:
    """W1 f1 - W2 f2 -> (W1-W2) + |f1-f2|: when borrowing is needed, subtracts the smaller
    fractional part from the larger instead (3 1/4 - 1 3/4 -> 2 2/4).

    Assumes the fractional parts are brought to a common denominator correctly.
    """
    (w1, f1), (w2, f2) = _parts(p.operands[0]), _parts(p.operands[1])
    return (w1 - w2) + abs(f1 - f2)


@rule(
    "mixed_sub_borrow_keep_whole",
    ops={"sub"},
    # When borrowing is needed the rule gives the answer + 1, never the answer; otherwise the
    # student does not borrow and gets the answer.
    coincides=lambda p: _non_negative(p) and _no_borrow(p),
    coincides_vi="không cần mượn: phần phân số của số bị trừ không nhỏ hơn của số trừ",
)
def mixed_sub_borrow_keep_whole(p: Problem) -> Fraction:
    """W1 f1 - W2 f2 with f1 < f2 -> (W1-W2) + (1 + f1 - f2): borrows 1 for the fractional
    part but does not take it off the whole part (3 1/5 - 1 3/5 -> 2 3/5).
    """
    value = p.value()
    return value if _no_borrow(p) else value + 1
