"""Check the LLM endpoint with one small structured call (R7).

    uv run --env-file .env python -m learning_agent.llm.smoke "Phân số là gì?" [--record] [--no-log]

Always calls the provider, whatever `llm.mode` says: live, or record with --record (the answer is
then stored in `llm.replay_dir`). Each run spends one request of the quota. The call goes to
llm_call_log unless --no-log.
"""

import argparse
import sys

import psycopg
from psycopg.rows import TupleRow
from pydantic import BaseModel, Field

from learning_agent.config import load_settings
from learning_agent.db import connect
from learning_agent.llm.client import (
    CallLog,
    LLMClient,
    MemoryCallLog,
    StructuredResult,
)
from learning_agent.llm.errors import LLMError, LLMOutputInvalid
from learning_agent.llm.log import PgCallLog
from learning_agent.llm.request import LLMRequest, Message

CALL_SITE = "llm.smoke"
PROMPT_VERSION = "v1"
SYSTEM_PROMPT = (
    "Bạn là trợ lý dạy toán cho học sinh lớp 4–6. "
    "Trả lời câu hỏi bằng tiếng Việt, ngắn gọn, tối đa hai câu."
)


class SmokeAnswer(BaseModel):
    answer_vi: str = Field(min_length=1)


def smoke_request(question: str) -> LLMRequest:
    return LLMRequest(
        call_site=CALL_SITE,
        prompt_version=PROMPT_VERSION,
        messages=(
            Message(role="system", content=SYSTEM_PROMPT),
            Message(role="user", content=question),
        ),
    )


def run_smoke(client: LLMClient, question: str) -> StructuredResult[SmokeAnswer]:
    return client.structured(smoke_request(question), SmokeAnswer)


def format_result(result: StructuredResult[SmokeAnswer]) -> str:
    return "\n".join(
        [
            result.value.answer_vi,
            "",
            f"model {result.model} · mode {result.mode} · {result.latency_ms} ms · "
            f"tokens in {result.tokens_in} / out {result.tokens_out}",
            f"input hash {result.input_hash}",
        ]
    )


def _call(client: LLMClient, question: str) -> int:
    try:
        result = run_smoke(client, question)
    except LLMError as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        if isinstance(e, LLMOutputInvalid) and e.raw is not None:
            print(f"raw answer: {e.raw!r}", file=sys.stderr)
        return 1
    print(format_result(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One structured call to the configured LLM.")
    parser.add_argument("question", help="a short question (Vietnamese or English)")
    parser.add_argument(
        "--record", action="store_true", help="also store the answer in llm.replay_dir"
    )
    parser.add_argument("--no-log", action="store_true", help="do not write llm_call_log")
    args = parser.parse_args(argv)

    settings = load_settings().llm
    conn: psycopg.Connection[TupleRow] | None = None
    call_log: CallLog = MemoryCallLog()
    if not args.no_log:
        try:
            conn = connect()
        except (RuntimeError, psycopg.OperationalError) as e:
            print(
                f"cannot reach Postgres ({e}); use --no-log or `docker compose up -d`",
                file=sys.stderr,
            )
            return 1
        call_log = PgCallLog(conn)
    try:
        client = LLMClient.from_env(
            settings, call_log=call_log, mode="record" if args.record else "live"
        )
        return _call(client, args.question)
    except LLMError as e:  # configuration (missing key)
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    except psycopg.errors.UndefinedTable:
        print(
            "llm_call_log does not exist; run `python -m learning_agent.db.migrate`",
            file=sys.stderr,
        )
        return 1
    finally:
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    sys.exit(main())
