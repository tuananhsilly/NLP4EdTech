"""Parse a student's typed answer into an exact value and its written form (07 §9.1, M1-D8).

Whitelist only (07 §9.1 "parse an toàn"): one number literal of `mathx.numbers`, optionally
preceded by a minus sign, with surrounding spaces. No eval, no sympify. A minus sign is read
(M1-D1) so a wrong negative answer is graded as wrong instead of being sent back for retyping.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from learning_agent.mathx.numbers import NumberLiteral, match_number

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
