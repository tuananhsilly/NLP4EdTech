from collections.abc import Callable

from learning_agent.chat.answer import Answer, Citation
from learning_agent.chat.ask import format_answer
from learning_agent.chat.checks import Flag
from learning_agent.kb.retrieval import Hit


def test_an_answer_is_shown_with_sources_and_flags(make_hit: Callable[..., Hit]) -> None:
    hit = make_hit("m1:div", "Multiply by the reciprocal.", ["frac.div"], "Divide Fractions")
    result = Answer(
        status="answered",
        reason=None,
        text_vi="Em nhân với số nghịch đảo [1].",
        citations=[Citation(1, "m1:div", "Divide Fractions", "Prealgebra 2e", "OpenStax", "CC")],
        sources=[hit],
        flags=[Flag("uncited_sentence", "Một câu không có nguồn ở đây.")],
        top_cosine=0.7123,
        prompt_version="v1",
        input_hash="ab" * 32,
    )
    assert format_answer("Chia phân số?", result, 2.34).splitlines() == [
        "? Chia phân số?",
        "[answered] cosine 0.712 · prompt v1 · 2.3 s · hash abababababab",
        "Em nhân với số nghịch đảo [1].",
        "Nguồn:",
        "  [1] Divide Fractions (m1:div) — OpenStax",
        "Cờ:",
        "  uncited_sentence: Một câu không có nguồn ở đây.",
    ]


def test_a_refusal_shows_its_reason_without_hash() -> None:
    result = Answer(
        "refused", "out_of_scope", "Mình chưa có tài liệu.", [], [], [], 0.4, "v1", None
    )
    assert format_answer("Thủ đô?", result, 0.5).splitlines()[1] == (
        "[refused (out_of_scope)] cosine 0.400 · prompt v1 · 0.5 s"
    )
