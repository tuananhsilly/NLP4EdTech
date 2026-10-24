"""The user message of `chat.answer`: numbered sources, glossary and question in tagged blocks.

Sources are numbered [1]..[k] in rank order; the model cites these numbers, which code maps back
to chunk ids. Chunk text and the question are data (07 §15.3): a tag of this message written
inside them is neutralised, so they cannot close a block and pose as instructions.
"""

import re
from dataclasses import dataclass

from learning_agent.domain import Glossary
from learning_agent.kb.retrieval import Hit

_OWN_TAGS = re.compile(r"<(?=/?(?:sources?|glossary|question)\b)", re.IGNORECASE)


@dataclass(frozen=True)
class Context:
    sources: list[Hit]  # sources[n - 1] is cited as [n]
    user_message: str


def _data(text: str) -> str:
    return _OWN_TAGS.sub("‹", text)


def build_context(question: str, hits: list[Hit], glossary: Glossary) -> Context:
    blocks = ["<sources>"]
    for n, hit in enumerate(hits, start=1):
        section = _data(hit.section_title).replace('"', "'")
        blocks += [f'<source n="{n}" section="{section}">', _data(hit.text), "</source>"]
    blocks.append("</sources>")

    # General terms, terms of the hit skills, and terms the sources use although they belong to
    # another skill (R8-RV2: a simplify chunk speaks of equivalent fractions).
    skills = {skill for hit in hits for skill in hit.skills}
    written = {t.en for hit in hits for t in glossary.terms_found(hit.text)}
    terms = [
        t for t in glossary.terms() if t.skill_id is None or t.skill_id in skills or t.en in written
    ]
    blocks += ["", "<glossary>", *(f"{t.en} → {t.vi}" for t in terms), "</glossary>"]
    blocks += ["", "<question>", _data(question.strip()), "</question>"]
    return Context(sources=list(hits), user_message="\n".join(blocks) + "\n")
