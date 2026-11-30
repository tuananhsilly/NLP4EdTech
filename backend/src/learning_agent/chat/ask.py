"""Ask the assistant from the command line (R8): retrieval + LLM answer + checks.

    uv run --env-file .env python -m learning_agent.chat.ask "câu hỏi" ["câu khác" ...] [--record]

Calls the LLM for real unless config `llm.mode` is replay (each answered question spends one
request of the quota; refused questions spend none). --record also stores the answers in
`llm.replay_dir`. Calls are logged to llm_call_log unless --no-log.
"""

import argparse
import sys
import time

import psycopg

from learning_agent.chat.answer import Answer, answer
from learning_agent.config import load_settings
from learning_agent.db import connect
from learning_agent.domain import load_glossary, load_skills
from learning_agent.kb import store
from learning_agent.kb.embedder import SentenceTransformerEmbedder
from learning_agent.kb.skill_map import DEFAULT_GLOSSARY, DEFAULT_SKILLS
from learning_agent.llm.client import CallLog, LLMClient, MemoryCallLog
from learning_agent.llm.errors import LLMConfigError
from learning_agent.llm.log import PgCallLog


def format_answer(question: str, result: Answer, seconds: float) -> str:
    cosine = "—" if result.top_cosine is None else f"{result.top_cosine:.3f}"
    status = result.status + (f" ({result.reason})" if result.reason else "")
    lines = [
        f"? {question}",
        f"[{status}] cosine {cosine} · prompt {result.prompt_version} · {seconds:.1f} s"
        + (f" · hash {result.input_hash[:12]}" if result.input_hash else ""),
        result.text_vi,
    ]
    if result.citations:
        lines.append("Nguồn:")
        lines += [
            f"  [{c.n}] {c.section_title} ({c.chunk_id}) — {c.attribution}"
            for c in result.citations
        ]
    if result.flags:
        lines.append("Cờ:")
        lines += [f"  {f.kind}: {f.detail}" for f in result.flags]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer questions from the knowledge base.")
    parser.add_argument("questions", nargs="+", help="one or more questions (Vietnamese)")
    parser.add_argument("--record", action="store_true", help="store answers in llm.replay_dir")
    parser.add_argument("--no-log", action="store_true", help="do not write llm_call_log")
    args = parser.parse_args(argv)

    settings = load_settings()
    skills = load_skills(DEFAULT_SKILLS)
    glossary = load_glossary(DEFAULT_GLOSSARY, skills)
    try:
        conn = connect()
    except (RuntimeError, psycopg.OperationalError) as e:
        print(f"cannot reach Postgres ({e}); run `docker compose up -d`", file=sys.stderr)
        return 1

    with conn:
        call_log: CallLog = MemoryCallLog() if args.no_log else PgCallLog(conn)
        try:
            llm = LLMClient.from_env(
                settings.llm, call_log=call_log, mode="record" if args.record else None
            )
        except LLMConfigError as e:
            print(f"{type(e).__name__}: {e}", file=sys.stderr)
            return 1
        embedder = SentenceTransformerEmbedder(settings.embedding)
        if store.embedding_dim(conn) != embedder.dim:
            print("chunk.embedding does not match the model; run the ingest first", file=sys.stderr)
            return 1
        for i, question in enumerate(args.questions):
            start = time.perf_counter()
            result = answer(
                question,
                conn=conn,
                embedder=embedder,
                glossary=glossary,
                skills=skills,
                settings=settings,
                llm=llm,
            )
            seconds = time.perf_counter() - start
            print(("\n" if i else "") + format_answer(question, result, seconds), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
