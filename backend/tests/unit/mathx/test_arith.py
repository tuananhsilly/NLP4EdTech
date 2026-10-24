from fractions import Fraction

import pytest

from learning_agent.mathx.arith import ArithmeticParseError, check_equalities, parse_number_expr


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("3/4", Fraction(3, 4)),
        ("2 3/4", Fraction(11, 4)),  # mixed number
        ("0,5", Fraction(1, 2)),  # Vietnamese decimal comma
        ("0.25", Fraction(1, 4)),
        ("12", Fraction(12)),
        ("2 : 1/2", Fraction(4)),  # a written fraction binds tighter than any operator
        ("6 / 3", Fraction(2)),  # with spaces, "/" is the division operator
        ("1 + 2 × 3", Fraction(7)),
        ("(1 + 2) × 3", Fraction(9)),
        ("3 × 2/5", Fraction(6, 5)),
        ("5/6 − 1/3", Fraction(1, 2)),  # U+2212 minus
        ("5/6 - 1/3", Fraction(1, 2)),
        ("3/4 ÷ 3/8", Fraction(2)),
        ("2 · 1/4", Fraction(1, 2)),
        ("−1/2 + 1", Fraction(1, 2)),
        ("8 : 2 : 2", Fraction(2)),  # left-associative
    ],
)
def test_expressions_are_evaluated_exactly(text: str, value: Fraction) -> None:
    assert parse_number_expr(text) == value


@pytest.mark.parametrize("text", ["", "x + 1", "1/2 3/4", "(1 + 2", "1 +", "2 ** 3", "1. 2/3"])
def test_malformed_expressions_raise(text: str) -> None:
    with pytest.raises(ArithmeticParseError):
        parse_number_expr(text)


@pytest.mark.parametrize(
    "text",
    [
        "Ta có 1/2 + 1/3 = 5/6 [2].",
        "Chia cho phân số: 2 : 1/2 = 4.",
        "Vì 0,5 = 1/2 nên hai số bằng nhau.",
        "Hỗn số 2 3/4 = 11/4 [1]",
        "Rút gọn: 6/8 = 3/4.",
        "Nhân: 3 × 2/5 = 6/5",
        "Ví dụ: 1/2 = 2/4 = 4/8.",
    ],
)
def test_correct_equalities_are_not_flagged(text: str) -> None:
    report = check_equalities(text)
    assert report.wrong == []
    assert len(report.correct) == 1
    assert report.unchecked == []


@pytest.mark.parametrize(
    ("text", "span"),
    [
        ("Cộng tử với tử, mẫu với mẫu: 1/2 + 1/3 = 2/5 [1].", "1/2 + 1/3 = 2/5"),
        ("Ta thấy 1/2 = 2/3.", "1/2 = 2/3"),
        ("Do đó 1/2 = 2/4 = 3/4.", "1/2 = 2/4 = 3/4"),
        ("Phép chia 3 : 0 = 0 là sai.", "3 : 0 = 0"),
    ],
)
def test_wrong_equalities_are_flagged(text: str, span: str) -> None:
    report = check_equalities(text)
    assert [e.text for e in report.wrong] == [span]
    assert report.correct == []


def test_division_by_zero_is_wrong_without_values() -> None:
    [wrong] = check_equalities("3 : 0 = 0").wrong
    assert wrong.values == ()


def test_wrong_equation_keeps_the_value_of_each_side() -> None:
    [wrong] = check_equalities("1/2 + 1/3 = 2/5").wrong
    assert wrong.values == (Fraction(5, 6), Fraction(2, 5))


@pytest.mark.parametrize(
    "text",
    [
        "Các số 1, 2, 3 đều là số tự nhiên.",  # no "=" at all
        "Học sinh lớp 4–6 học phân số.",  # en dash is not a minus
        "1/3 ≈ 0,33",  # approximations are not checked
    ],
)
def test_text_without_checkable_equalities_is_ignored(text: str) -> None:
    report = check_equalities(text)
    assert (report.correct, report.wrong, report.unchecked) == ([], [], [])


@pytest.mark.parametrize(
    ("text", "unchecked"),
    [("Nếu x = 3 thì sao?", "= 3"), ("Kết quả = 3/4", "= 3/4")],
)
def test_equalities_with_words_are_counted_as_unchecked(text: str, unchecked: str) -> None:
    report = check_equalities(text)
    assert report.unchecked == [unchecked]
    assert report.wrong == []


def test_several_equalities_in_one_text() -> None:
    text = "Ta có 1/2 = 2/4, còn 1/3 + 1/3 = 2/6. Cuối cùng 2/3 × 3 = 2."
    report = check_equalities(text)
    assert [e.text for e in report.correct] == ["1/2 = 2/4", "2/3 × 3 = 2"]
    assert [e.text for e in report.wrong] == ["1/3 + 1/3 = 2/6"]


def test_a_comma_followed_by_a_space_separates_equalities() -> None:
    report = check_equalities("1/2 = 2/4, 1/3 = 2/6")
    assert [e.text for e in report.correct] == ["1/2 = 2/4", "1/3 = 2/6"]
