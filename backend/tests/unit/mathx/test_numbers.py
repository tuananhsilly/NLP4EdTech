from fractions import Fraction

import pytest

from learning_agent.mathx.numbers import NumberLiteral, match_number


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12", NumberLiteral("12", "integer", Fraction(12))),
        ("3/4", NumberLiteral("3/4", "fraction", Fraction(3, 4), None, 3, 4)),
        ("6/8", NumberLiteral("6/8", "fraction", Fraction(3, 4), None, 6, 8)),
        ("2 3/4", NumberLiteral("2 3/4", "mixed", Fraction(11, 4), 2, 3, 4)),
        ("2  6/8", NumberLiteral("2  6/8", "mixed", Fraction(11, 4), 2, 6, 8)),
        ("0,5", NumberLiteral("0,5", "decimal", Fraction(1, 2))),
        ("0.50", NumberLiteral("0.50", "decimal", Fraction(1, 2))),
    ],
)
def test_each_form_keeps_value_and_written_parts(text: str, expected: NumberLiteral) -> None:
    assert match_number(text) == expected


def test_match_starts_at_the_given_position_and_stops_at_the_number() -> None:
    literal = match_number("x = 3/4 + 1", 4)
    assert literal is not None
    assert (literal.text, literal.value) == ("3/4", Fraction(3, 4))


@pytest.mark.parametrize("text", ["", "a", "-1", "/4", " 3"])
def test_no_number_at_position_gives_none(text: str) -> None:
    assert match_number(text) is None


@pytest.mark.parametrize("text", ["1/0", "2 1/0"])
def test_zero_denominator_raises(text: str) -> None:
    with pytest.raises(ZeroDivisionError):
        match_number(text)
