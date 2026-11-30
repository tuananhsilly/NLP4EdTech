"""Machine-readable problem: one binary operation on two fractions (ADR-14 §2).

Lives in `mathx`, the lowest layer, so both `domain` (misconception rules) and `spec`
(the `problem` field of an ActivitySpec) can use it without importing each other.
"""

import re
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict

from learning_agent.mathx.numbers import match_number

type Op = Literal["add", "sub", "mul", "div"]

# Operator symbols accepted by `parse_problem`, as written in the curriculum data files.
_OPS: dict[str, Op] = {"+": "add", "-": "sub", "−": "sub", "×": "mul", "*": "mul", ":": "div"}
_OP = re.compile(r"\s+([+\-−×*:])\s+")


class Problem(BaseModel):
    """Machine-readable problem, so misconception rules can compute on it (ADR-14 §2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op: Op
    operands: tuple[Fraction, Fraction]

    def value(self) -> Fraction:
        a, b = self.operands
        match self.op:
            case "add":
                return a + b
            case "sub":
                return a - b
            case "mul":
                return a * b
            case "div":
                return a / b


def parse_problem(text: str) -> Problem:
    """Read "a op b" (e.g. "1/2 + 1/3", "2 1/3 × 3/4"); the operator needs spaces around it.

    Raises ValueError when the text is not exactly two numbers and one operator.
    """
    parts = _OP.split(text.strip())
    if len(parts) != 3:
        raise ValueError(f"not 'a op b': {text!r}")
    left, symbol, right = parts
    return Problem(op=_OPS[symbol], operands=(_whole_number(left), _whole_number(right)))


def _whole_number(text: str) -> Fraction:
    literal = match_number(text)
    if literal is None or literal.text != text:
        raise ValueError(f"not a number: {text!r}")
    return literal.value
