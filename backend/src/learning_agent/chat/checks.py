"""Deterministic checks of a generated answer (07 §11 `chat.citations`).

- Citations: a [n] outside 1..n_sources is removed and flagged; sentences with content but no
  citation are flagged (for evaluation only).
- Arithmetic: every explicit equality is recomputed with exact fractions (`mathx`).
- Terminology: wrong-meaning and non-canonical Vietnamese terms of the glossary (ADR-15).
- Markup: LaTeX or Markdown, which the HTML page does not render.

Only flags are produced here; what they mean for the answer is decided in `chat.answer`.
"""

import re
from dataclasses import dataclass
from typing import Literal

from learning_agent.domain import Glossary
from learning_agent.mathx.arith import check_equalities

type FlagKind = Literal[
    "invalid_citation",
    "uncited_sentence",
    "arithmetic",
    "unchecked_equation",
    "forbidden_term",
    "noncanonical_term",
    "markup",
]

MIN_WORDS = 4  # shorter sentences ("Chào em!") need no citation

_CITATION = re.compile(r"\[(\d+)\]")
_LEADING_CITATIONS = re.compile(r"^(?:\[\d+\]\s*)+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"\w+")
_MARKUP = re.compile(r"\\[a-zA-Z]+|\$|\*\*|^#+ ", re.MULTILINE)


@dataclass(frozen=True)
class Flag:
    kind: FlagKind
    detail: str


@dataclass(frozen=True)
class CheckResult:
    text: str  # invalid citations removed
    cited: list[int]  # valid source numbers, in order of first appearance
    flags: list[Flag]


def _remove_invalid_citations(
    text: str, n_sources: int, flags: list[Flag]
) -> tuple[str, list[int]]:
    cited: list[int] = []

    def keep(match: re.Match[str]) -> str:
        n = int(match[1])
        if 1 <= n <= n_sources:
            if n not in cited:
                cited.append(n)
            return match[0]
        flags.append(Flag("invalid_citation", match[0]))
        return ""

    text = _CITATION.sub(keep, text)
    text = re.sub(r"[ \t]+([.,!?])", r"\1", text)  # the space a removed marker left behind
    return re.sub(r"[ \t]{2,}", " ", text).strip(), cited


def _uncited_sentences(text: str) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_BREAK.split(text) if s.strip()]
    cited = [bool(_CITATION.search(s)) for s in sentences]
    for i, sentence in enumerate(sentences):
        if i > 0 and _LEADING_CITATIONS.match(sentence):  # "... mẫu số. [1] Em nhớ nhé."
            cited[i - 1] = True
            rest = _LEADING_CITATIONS.sub("", sentence)
            cited[i] = bool(_CITATION.search(rest))
            sentences[i] = rest
    return [
        s
        for s, has_citation in zip(sentences, cited, strict=True)
        if not has_citation and len(_WORD.findall(s)) >= MIN_WORDS
    ]


def check_answer(text: str, *, n_sources: int, glossary: Glossary) -> CheckResult:
    flags: list[Flag] = []
    text, cited = _remove_invalid_citations(text, n_sources, flags)
    flags += [Flag("uncited_sentence", s) for s in _uncited_sentences(text)]
    report = check_equalities(text)
    flags += [Flag("arithmetic", e.text) for e in report.wrong]
    flags += [Flag("unchecked_equation", s) for s in report.unchecked]
    flags += [
        Flag("forbidden_term", f"{phrase} (dùng: {term.vi})")
        for phrase, term in glossary.forbidden_found(text)
    ]
    flags += [
        Flag("noncanonical_term", f"{phrase} (dùng: {term.vi})")
        for phrase, term in glossary.noncanonical_found(text)
    ]
    flags += [Flag("markup", m.group()) for m in _MARKUP.finditer(text)][:1]
    return CheckResult(text=text, cited=cited, flags=flags)
