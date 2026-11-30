"""`PgCallLog`: the call log in Postgres (table `llm_call_log`, migration 0003)."""

import psycopg
from psycopg.rows import TupleRow

from learning_agent.llm.client import CallRecord

_INSERT = """
    INSERT INTO llm_call_log (ts, call_site, prompt_version, model, input_hash, mode,
                              tokens_in, tokens_out, latency_ms, ok, error, ref_type, ref_id)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


class PgCallLog:
    """Writes each record at once; with an autocommit connection (db.connect) it is kept even
    when the caller then fails."""

    def __init__(self, conn: psycopg.Connection[TupleRow]) -> None:
        self._conn = conn

    def write(self, record: CallRecord) -> None:
        self._conn.execute(
            _INSERT,
            (
                record.ts,
                record.call_site,
                record.prompt_version,
                record.model,
                record.input_hash,
                record.mode,
                record.tokens_in,
                record.tokens_out,
                record.latency_ms,
                record.ok,
                record.error,
                record.ref_type,
                record.ref_id,
            ),
        )
