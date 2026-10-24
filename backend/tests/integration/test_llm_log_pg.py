"""PgCallLog against a real Postgres (skipped without one; see conftest.py)."""

from collections.abc import Iterator
from dataclasses import astuple, replace
from datetime import UTC, datetime

import psycopg
import pytest
from psycopg.rows import TupleRow

from learning_agent.db import connect
from learning_agent.db.migrate import migrate
from learning_agent.llm.client import CallRecord
from learning_agent.llm.log import PgCallLog

Connection = psycopg.Connection[TupleRow]

RECORD = CallRecord(
    ts=datetime(2026, 10, 25, 8, 30, tzinfo=UTC),
    call_site="chat.answer",
    prompt_version="v1",
    model="gemini-reported",
    input_hash="ab" * 32,
    mode="live",
    tokens_in=11,
    tokens_out=None,
    latency_ms=840,
    ok=True,
    error=None,
    ref_type="session",
    ref_id="42",
)

COLUMNS = (
    "ts, call_site, prompt_version, model, input_hash, mode, tokens_in, tokens_out, "
    "latency_ms, ok, error, ref_type, ref_id"
)


@pytest.fixture
def conn(database_url: str) -> Iterator[Connection]:
    with connect(database_url) as c:
        migrate(c)
        yield c
        c.execute("TRUNCATE llm_call_log")


def test_a_record_is_stored_column_for_column(conn: Connection) -> None:
    PgCallLog(conn).write(RECORD)
    rows = conn.execute(f"SELECT {COLUMNS}, cost_est FROM llm_call_log").fetchall()
    assert rows == [(*astuple(RECORD), None)]  # COLUMNS follow the field order


def test_failed_calls_are_stored_with_their_error(conn: Connection) -> None:
    failed = replace(RECORD, ok=False, error="LLMUnavailable: HTTP 500", tokens_in=None)
    PgCallLog(conn).write(failed)
    assert conn.execute("SELECT ok, error FROM llm_call_log").fetchall() == [
        (False, "LLMUnavailable: HTTP 500")
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"input_hash": "not-a-hash"},
        {"mode": "offline"},
        {"latency_ms": -1},
        {"ok": False},  # a failed call must say why
        {"error": "LLMUnavailable: HTTP 500"},  # and a successful one has no error
    ],
)
def test_the_table_rejects_inconsistent_rows(conn: Connection, changes: dict[str, object]) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        PgCallLog(conn).write(replace(RECORD, **changes))  # type: ignore[arg-type]
