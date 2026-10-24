from learning_agent.chat.checks import check_answer
from learning_agent.domain import Glossary

GOOD = (
    "Muốn chia hai phân số, em nhân phân số thứ nhất với số nghịch đảo của phân số thứ hai [2]. "
    "Ví dụ: 3/4 : 3/8 = 3/4 × 8/3 = 2 [1][2]."
)


def kinds(text: str, glossary: Glossary, n_sources: int = 5) -> list[str]:
    return [f.kind for f in check_answer(text, n_sources=n_sources, glossary=glossary).flags]


def test_a_good_answer_has_no_flags_and_lists_citations_in_order(glossary: Glossary) -> None:
    result = check_answer(GOOD, n_sources=5, glossary=glossary)
    assert result.flags == []
    assert result.cited == [2, 1]
    assert result.text == GOOD


def test_citations_outside_the_context_are_removed(glossary: Glossary) -> None:
    text = "Phân số có tử số và mẫu số [9]. Mẫu số cho biết số phần bằng nhau [0][1]."
    result = check_answer(text, n_sources=5, glossary=glossary)
    assert result.text == "Phân số có tử số và mẫu số. Mẫu số cho biết số phần bằng nhau [1]."
    assert result.cited == [1]
    invalid = [f.detail for f in result.flags if f.kind == "invalid_citation"]
    assert invalid == ["[9]", "[0]"]
    assert [f.kind for f in result.flags if f.kind != "invalid_citation"] == ["uncited_sentence"]


def test_sentences_without_citation_are_flagged_but_short_ones_are_not(
    glossary: Glossary,
) -> None:
    text = "Chào em! Phân số gồm tử số và mẫu số. Tử số nằm trên gạch phân số [1]."
    result = check_answer(text, n_sources=5, glossary=glossary)
    assert [(f.kind, f.detail) for f in result.flags] == [
        ("uncited_sentence", "Phân số gồm tử số và mẫu số.")
    ]


def test_a_citation_written_after_the_full_stop_still_counts(glossary: Glossary) -> None:
    assert kinds("Phân số gồm tử số và mẫu số. [1] Em nhớ nhé.", glossary) == []


def test_wrong_arithmetic_is_flagged(glossary: Glossary) -> None:
    result = check_answer(
        "Ta cộng tử với tử và mẫu với mẫu: 1/2 + 1/3 = 2/5 [1].", n_sources=5, glossary=glossary
    )
    assert [(f.kind, f.detail) for f in result.flags] == [("arithmetic", "1/2 + 1/3 = 2/5")]


def test_equalities_that_cannot_be_checked_are_counted(glossary: Glossary) -> None:
    assert kinds("Nếu x = 3/4 thì phân số đó là 3/4 [1].", glossary) == ["unchecked_equation"]


def test_terms_against_the_glossary_are_flagged(glossary: Glossary) -> None:
    result = check_answer(
        "Số đối của 2/3 là 3/2 [1]. Phân số đảo ngược của 2/3 là 3/2 [1].",
        n_sources=5,
        glossary=glossary,
    )
    assert [(f.kind, f.detail) for f in result.flags] == [
        ("forbidden_term", "số đối (dùng: số nghịch đảo)"),
        ("noncanonical_term", "phân số đảo ngược (dùng: số nghịch đảo)"),
    ]


def test_latex_and_markdown_are_flagged(glossary: Glossary) -> None:
    assert kinds("Kết quả là $\\frac{1}{2}$ [1].", glossary) == ["markup"]
    assert kinds("Kết quả là **1/2** nhé em [1].", glossary) == ["markup"]
