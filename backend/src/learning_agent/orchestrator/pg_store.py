"""Postgres event store (migration 0004): one row per event, appended in one transaction."""

import uuid
from collections.abc import Callable
from typing import Any

import psycopg
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from learning_agent.orchestrator.events import Event, EventKind, SessionNotFound

type Connect = Callable[[], psycopg.Connection[TupleRow]]


class PgEventStore:
    def __init__(self, connect: Connect) -> None:
        self._connect = connect

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute("INSERT INTO learning_session (id) VALUES (%s)", (session_id,))
        return session_id

    def append(self, session_id: str, events: list[tuple[EventKind, dict[str, Any]]]) -> None:
        with self._connect() as conn, conn.transaction():
            row = conn.execute(
                "SELECT id FROM learning_session WHERE id = %s FOR UPDATE", (_uuid(session_id),)
            ).fetchone()
            if row is None:
                raise SessionNotFound(session_id)
            last = conn.execute(
                "SELECT coalesce(max(seq), 0) FROM learning_event WHERE session_id = %s",
                (session_id,),
            ).fetchone()
            seq = int(last[0]) if last else 0
            for kind, payload in events:
                seq += 1
                conn.execute(
                    "INSERT INTO learning_event (session_id, seq, kind, payload)"
                    " VALUES (%s, %s, %s, %s)",
                    (session_id, seq, kind, Jsonb(payload)),
                )

    def events(self, session_id: str) -> list[Event]:
        with self._connect() as conn:
            if (
                conn.execute(
                    "SELECT 1 FROM learning_session WHERE id = %s", (_uuid(session_id),)
                ).fetchone()
                is None
            ):
                raise SessionNotFound(session_id)
            rows = conn.execute(
                "SELECT seq, kind, payload FROM learning_event WHERE session_id = %s ORDER BY seq",
                (session_id,),
            ).fetchall()
        return [Event(seq=r[0], kind=r[1], payload=r[2]) for r in rows]


def _uuid(session_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(session_id)
    except ValueError:
        raise SessionNotFound(session_id) from None
