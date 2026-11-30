"""Check the explicit equalities of a text ("1/2 + 1/3 = 5/6") with exact fractions (R8).

Numbers are read the way they are written on paper, in Vietnamese or in the textbook's notation:
- "3/4" without spaces is one fraction and binds tighter than any operator, so "2 : 1/2" = 4;
- "2 3/4" is a mixed number; "0,5" and "0.5" are decimals;
- operators: + − - × · * ÷ : and "/" with spaces around it; parentheses; unary minus.

Only explicit equalities are checked; claims in words ("6/8 rút gọn được 3/4") are not. Parsing
uses a whitelist tokenizer and a small recursive-descent parser: no eval, no sympify.
"""

import re
from dataclasses import dataclass
from fractions import Fraction

from learning_agent.mathx.numbers import NUMBER_PATTERN, literal_from_match


class ArithmeticParseError(ValueError):
    """The text is not an arithmetic expression of the supported form."""


@dataclass(frozen=True)
class Equation:
    text: str  # the span as written, e.g. "1/2 + 1/3 = 2/5"
    values: tuple[Fraction, ...]  # value of each side; empty when a side divides by zero


@dataclass(frozen=True)
class EqualityReport:
    correct: list[Equation]
    wrong: list[Equation]
    unchecked: list[str]  # spans with "=" whose sides do not parse (words, variables)


_TOKEN = re.compile(
    rf"""\s*(?:
        {NUMBER_PATTERN}
      | (?P<op>[+\-−×·*÷:/])
      | (?P<paren>[()])
    )""",
    re.VERBOSE,
)
_ADD = {"+": 1, "-": -1, "−": -1}
_MUL = {"×", "·", "*", "÷", ":", "/"}
_DIV = {"÷", ":", "/"}

type _Token = Fraction | str

# Characters an equality may contain; a span is a maximal run of them on one line.
_SPAN = re.compile(r"[0-9+\-−×·*÷:/().,=\t ]+")
# ", " and ";" separate equalities written one after another.
_SEPARATOR = re.compile(r",\s+|;")


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if match is None:
            raise ArithmeticParseError(f"unexpected character at {pos}: {text[pos:]!r}")
        pos = match.end()
        literal = literal_from_match(match)
        tokens.append(literal.value if literal else match["op"] or match["paren"])
    return tokens


class _Parser:
    """expr := term (("+" | "−") term)* · term := factor (("×" | "÷" | ...) factor)*
    · factor := "−" factor | number | "(" expr ")"."""

    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> _Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> _Token:
        token = self.peek()
        if token is None:
            raise ArithmeticParseError("unexpected end of expression")
        self.pos += 1
        return token

    def expr(self) -> Fraction:
        value = self.term()
        while isinstance(op := self.peek(), str) and op in _ADD:
            self.pos += 1
            value += _ADD[op] * self.term()
        return value

    def term(self) -> Fraction:
        value = self.factor()
        while isinstance(op := self.peek(), str) and op in _MUL:
            self.pos += 1
            right = self.factor()
            value = value / right if op in _DIV else value * right
        return value

    def factor(self) -> Fraction:
        token = self.take()
        if isinstance(token, Fraction):
            return token
        if token in ("-", "−"):
            return -self.factor()
        if token == "(":
            value = self.expr()
            if self.take() != ")":
                raise ArithmeticParseError("missing closing parenthesis")
            return value
        raise ArithmeticParseError(f"unexpected {token!r}")


def parse_number_expr(text: str) -> Fraction:
    """Exact value of an arithmetic expression; raises ArithmeticParseError or ZeroDivisionError."""
    parser = _Parser(_tokenize(text))
    value = parser.expr()
    if parser.peek() is not None:
        raise ArithmeticParseError(f"unexpected {parser.peek()!r} after a complete expression")
    return value


def check_equalities(text: str) -> EqualityReport:
    correct: list[Equation] = []
    wrong: list[Equation] = []
    unchecked: list[str] = []
    for span in _SPAN.finditer(text):
        for part in _SEPARATOR.split(span.group()):
            equation = part.strip(" \t,.:")
            if "=" not in equation or not any(c.isdigit() for c in equation):
                continue
            try:
                values = tuple(parse_number_expr(side) for side in equation.split("="))
            except ArithmeticParseError:
                unchecked.append(equation)
                continue
            except ZeroDivisionError:
                wrong.append(Equation(equation, ()))
                continue
            target = correct if all(v == values[0] for v in values) else wrong
            target.append(Equation(equation, values))
    return EqualityReport(correct, wrong, unchecked)
