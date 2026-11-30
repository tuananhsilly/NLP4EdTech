"""Seam 3 (M1 spec): `parse_answer`. Ticket 02: value, sign and error codes."""

from fractions import Fraction

import pytest

from learning_agent.mathx.parse import AnswerParseError, parse_answer


@pytest.mark.parametrize(
    ("raw", "value", "form"),
    [
        ("3", Fraction(3), "integer"),
        (" 3/4 ", Fraction(3, 4), "fraction"),
        ("2 3/4", Fraction(11, 4), "mixed"),
        ("0,5", Fraction(1, 2), "decimal"),
        ("-1/6", Fraction(-1, 6), "fraction"),
        ("− 2", Fraction(-2), "integer"),
    ],
)
def test_one_number_is_read_with_its_form(raw: str, value: Fraction, form: str) -> None:
    parsed = parse_answer(raw)
    assert (parsed.value, parsed.literal.form, parsed.negative) == (value, form, value < 0)


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("3/a", "invalid"),
        ("1/2 + 1/3", "invalid"),
        ("3 / 4", "invalid"),
        ("--1", "invalid"),
        ("1/0", "zero_denominator"),
    ],
)
def test_anything_else_is_a_coded_parse_error(raw: str, code: str) -> None:
    with pytest.raises(AnswerParseError) as info:
        parse_answer(raw)
    assert info.value.code == code
