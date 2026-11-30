"""Parse a student's typed answer into an exact value and its written form (07 §9.1, M1-D8).

Whitelist only (07 §9.1 "parse an toàn"): one number literal of `mathx.numbers`, optionally
preceded by a minus sign, with surrounding spaces. No eval, no sympify. A minus sign is read
(M1-D1) so a wrong negative answer is graded as wrong instead of being sent back for retyping.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from learning_agent.mathx.numbers import NumberForm, NumberLiteral, match_number

type ParseErrorCode = Literal["empty", "invalid", "zero_denominator"]


class AnswerParseError(ValueError):
    def __init__(self, code: ParseErrorCode, raw: str) -> None:
        super().__init__(f"{code}: {raw!r}")
        self.code: ParseErrorCode = code


@dataclass(frozen=True)
class ParsedAnswer:
    value: Fraction  # signed
    negative: bool
    literal: NumberLiteral  # the unsigned number as written


def parse_answer(raw: str) -> ParsedAnswer:
    text = raw.strip()
    if not text:
        raise AnswerParseError("empty", raw)
    negative = text[0] in "-−"
    body = text[1:].lstrip() if negative else text
    try:
        literal = match_number(body)
    except ZeroDivisionError:
        raise AnswerParseError("zero_denominator", raw) from None
    if literal is None or literal.text != body:
        raise AnswerParseError("invalid", raw)
    return ParsedAnswer(-literal.value if negative else literal.value, negative, literal)


def format_answer(value: Fraction, form: NumberForm) -> str:
    """Write `value` in `form` with a decimal comma; the result parses back to the same form.

    - integer: only a whole value ("3").
    - fraction: always "a/b" in lowest terms, also for a whole value ("3/1").
    - mixed: "w n/d" only when the value is above 1 and not whole; otherwise no mixed form exists.
    - decimal: fewest digits, only when the lowest-terms denominator has no prime factor but
      2 and 5; a whole value keeps one digit ("3,0") so it still reads as a decimal.
    A negative value gets a leading "-". Raises ValueError when `value` has no such form.
    """
    sign = "-" if value < 0 else ""
    mag = abs(value)
    num, den = mag.numerator, mag.denominator
    match form:
        case "integer":
            if den != 1:
                raise ValueError(f"{value} is not a whole number")
            body = str(num)
        case "fraction":
            body = f"{num}/{den}"
        case "mixed":
            if den == 1 or mag < 1:
                raise ValueError(f"{value} has no mixed-number form")
            whole, rest = divmod(num, den)
            body = f"{whole} {rest}/{den}"
        case "decimal":
            digits = 1
            while (10**digits) % den:
                digits += 1
                if digits > 64:
                    raise ValueError(f"{value} is not a finite decimal")
            text = str(num * 10**digits // den).rjust(digits + 1, "0")
            body = f"{text[:-digits]},{text[-digits:]}"
    return sign + body
