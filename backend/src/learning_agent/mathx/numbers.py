"""Read one number literal the way it is written on paper (shared by `arith` and `parse`).

Forms, tried in this order so the longest reading wins:
- mixed number "2 3/4" (whole, one or more spaces, fraction);
- fraction "3/4" (no spaces around "/");
- decimal "0,5" or "0.5";
- integer "12".

No sign: a leading minus is an operator in `arith` and is handled by the caller in `parse`.
"""

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

type NumberForm = Literal["integer", "fraction", "mixed", "decimal"]

NUMBER_PATTERN = r"""
    (?P<mixed>\d+)\s+(?P<mixed_num>\d+)/(?P<mixed_den>\d+)
  | (?P<frac_num>\d+)/(?P<frac_den>\d+)
  | (?P<decimal>\d+[.,]\d+)
  | (?P<int>\d+)
"""
_NUMBER = re.compile(NUMBER_PATTERN, re.VERBOSE)


@dataclass(frozen=True)
class NumberLiteral:
    """A number as written: its exact value, its form and the parts it was written with."""

    text: str
    form: NumberForm
    value: Fraction
    whole: int | None = None  # mixed only
    numerator: int | None = None  # fraction, and the fractional part of a mixed number
    denominator: int | None = None


def literal_from_match(match: re.Match[str]) -> NumberLiteral | None:
    """Build the literal from a match of a pattern that embeds NUMBER_PATTERN; None if no number.

    Raises ZeroDivisionError for a zero denominator ("1/0", "2 1/0").
    """
    text = match.group()
    if match["mixed"] is not None:
        whole, num, den = int(match["mixed"]), int(match["mixed_num"]), int(match["mixed_den"])
        return NumberLiteral(text, "mixed", whole + Fraction(num, den), whole, num, den)
    if match["frac_num"] is not None:
        num, den = int(match["frac_num"]), int(match["frac_den"])
        return NumberLiteral(text, "fraction", Fraction(num, den), None, num, den)
    if match["decimal"] is not None:
        return NumberLiteral(text, "decimal", Fraction(match["decimal"].replace(",", ".")))
    if match["int"] is not None:
        return NumberLiteral(text, "integer", Fraction(int(match["int"])))
    return None


def match_number(text: str, pos: int = 0) -> NumberLiteral | None:
    """The number literal starting exactly at `pos`, or None. Raises ZeroDivisionError."""
    match = _NUMBER.match(text, pos)
    return literal_from_match(match) if match else None
