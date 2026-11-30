"""Event store of learning sessions: in memory (tests) or Postgres (orchestrator.pg_store)."""

import json
import uuid
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

type EventKind = Literal["session_started", "activity_presented", "response_graded"]


class SessionNotFound(LookupError):
    pass


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    seq: int
    kind: EventKind
    payload: dict[str, Any]


class EventStore(Protocol):
    def create_session(self) -> str: ...

    def append(self, session_id: str, events: list[tuple[EventKind, dict[str, Any]]]) -> None:
        """Append all events in one transaction; raises SessionNotFound."""
        ...

    def events(self, session_id: str) -> list[Event]:
        """Events in order; raises SessionNotFound."""
        ...


class MemoryEventStore:
    def __init__(self) -> None:
        self._sessions: dict[str, list[Event]] = {}

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        self._sessions[session_id] = []
        return session_id

    def append(self, session_id: str, events: list[tuple[EventKind, dict[str, Any]]]) -> None:
        log = self._log(session_id)
        for kind, payload in events:
            # round-trip through JSON, as Postgres jsonb does, so tests catch unserializable data
            stored = json.loads(json.dumps(payload))
            log.append(Event(seq=len(log) + 1, kind=kind, payload=stored))

    def events(self, session_id: str) -> list[Event]:
        return list(self._log(session_id))

    def _log(self, session_id: str) -> list[Event]:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise SessionNotFound(session_id) from None
