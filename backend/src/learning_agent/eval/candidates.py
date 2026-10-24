"""Candidate chunks for labelling the retrieval gold set (R6-D2):

    uv run --env-file .env python -m learning_agent.eval.candidates --review /path/review.md
        [--gold eval/datasets/retrieval_gold.yaml] [--item q01 ...]

The pool of an item joins the top 20 of configurations R1, R2 and R2' for both its questions
with every chunk tagged with its skill, so that chunks the systems miss can still be labelled
(labelling only system output would inflate recall). The review file lists the proposed labels
in full and the other candidates by section and id, without ranks or scores, so the reviewer
judges each chunk on its content. The file holds chunk text, so it stays outside the repository.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import psycopg

from learning_agent.config import RetrievalSettings, load_settings
from learning_agent.db import connect
from learning_agent.domain import Glossary, SkillGraph, load_glossary, load_skills
from learning_agent.eval.configs import CONFIGS, run_config
from learning_agent.eval.gold import DEFAULT_GOLD, GoldItem, load_gold
from learning_agent.kb import store
from learning_agent.kb.embedder import Embedder, SentenceTransformerEmbedder
from learning_agent.kb.skill_map import DEFAULT_GLOSSARY, DEFAULT_SKILLS

POOL_CONFIGS = ("R1", "R2", "R2p")
POOL_DEPTH = 20


def candidate_ids(
    conn: store.Connection,
    embedder: Embedder,
    glossary: Glossary,
    skills: SkillGraph,
    settings: RetrievalSettings,
    item: GoldItem,
    *,
    depth: int = POOL_DEPTH,
) -> set[str]:
    ids = set(store.chunks_with_skill(conn, item.skill))
    for name in POOL_CONFIGS:
        for text in (item.queries.vi, item.queries.en):
            result = run_config(
                conn, embedder, glossary, skills, settings, CONFIGS[name], text, k=depth
            )
            ids.update(hit.chunk_id for hit in result.hits)
    return ids


def _order(row: store.HitRow) -> tuple[str, str, str]:
    return (row.id.split(":")[0], row.section_title, row.id)  # module, section, id


def review_markdown(
    pools: Sequence[tuple[GoldItem, Sequence[store.HitRow]]], preview_chars: int = 200
) -> str:
    lines = [
        "# Retrieval gold set: label review",
        "",
        "Mark a chunk `[x]` if it answers the question (fully or in an essential part), `[ ]`"
        " otherwise. Candidates are ordered by section, not by any system's ranking.",
    ]
    for item, rows in pools:
        by_id = {row.id: row for row in rows}
        lines += [
            "",
            f"## {item.id} ({item.split}) · {item.skill} · {item.kind}",
            f"- VI: {item.queries.vi}",
            f"- EN: {item.queries.en}",
        ]
        if item.note:
            lines.append(f"- Note: {item.note}")
        lines += ["", f"### Proposed labels ({len(item.relevant)})"]
        for chunk_id in item.relevant:
            row = by_id.get(chunk_id)
            if row is None:
                lines.append(f"- {chunk_id}: labelled but not in the KB")
                continue
            lines += [
                "",
                f"#### [x] {row.id} · {row.section_title} · {row.doc_type}",
                "",
                row.text,
            ]
        others = sorted((r for r in rows if r.id not in item.relevant), key=_order)
        lines += ["", f"### Other candidates ({len(others)})", ""]
        for row in others:
            preview = " ".join(row.text.split())[:preview_chars]
            lines.append(f"- [ ] `{row.id}` · {row.section_title} · {row.doc_type} · {preview}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a label review file for the gold set.")
    parser.add_argument("--review", type=Path, required=True, help="Markdown file to write")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--item", action="append", default=[], help="only these item ids")
    args = parser.parse_args(argv)

    settings = load_settings()
    skills = load_skills(DEFAULT_SKILLS)
    glossary = load_glossary(DEFAULT_GLOSSARY, skills)
    gold = load_gold(args.gold)
    items = [it for it in gold.items if not args.item or it.id in args.item]
    try:
        conn = connect()
    except psycopg.OperationalError as e:
        print(f"cannot reach Postgres ({e}); run `docker compose up -d`", file=sys.stderr)
        return 1
    with conn:
        embedder = SentenceTransformerEmbedder(settings.embedding)
        pools: list[tuple[GoldItem, Sequence[store.HitRow]]] = []
        for item in items:
            ids = candidate_ids(conn, embedder, glossary, skills, settings.retrieval, item)
            rows = store.get_hits(conn, sorted(ids | set(item.relevant)))
            pools.append((item, list(rows.values())))
    args.review.write_text(review_markdown(pools), encoding="utf-8")
    sizes = ", ".join(f"{item.id} {len(rows)}" for item, rows in pools)
    print(f"wrote {args.review} ({len(pools)} items; candidates: {sizes})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
