"""The real answering function behind the API: model loaded once, one connection per request.

Everything that can be checked before serving is checked at start-up (fail fast): the API key
when the LLM mode calls the provider, the database, and that `chunk.embedding` matches the
model. Each request then opens its own connection, logs its LLM call on it, and closes it.
"""

from collections.abc import Callable

import psycopg

from learning_agent.chat.answer import Answer, answer
from learning_agent.config import Settings
from learning_agent.db import connect
from learning_agent.domain import load_glossary, load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.itembank import build_bank
from learning_agent.kb import store
from learning_agent.kb.embedder import SentenceTransformerEmbedder
from learning_agent.kb.skill_map import DEFAULT_GLOSSARY, DEFAULT_SKILLS
from learning_agent.llm.client import CallLog, LLMClient, MemoryCallLog
from learning_agent.llm.log import PgCallLog
from learning_agent.orchestrator import Tutor
from learning_agent.orchestrator.pg_store import PgEventStore

from .app import Responder


class StartupError(RuntimeError):
    """The server cannot answer questions; the message says what to fix."""


def ping_db() -> bool:
    try:
        with connect() as conn:
            conn.execute("SELECT 1")
    except (RuntimeError, psycopg.OperationalError):
        return False
    return True


def build_responder(
    settings: Settings, *, call_log: Callable[[store.Connection], CallLog] = PgCallLog
) -> Responder:
    """`call_log` makes the log of a request's LLM call from its connection (tests keep it in
    memory, so replayed calls do not reach llm_call_log)."""
    skills = load_skills(DEFAULT_SKILLS)
    glossary = load_glossary(DEFAULT_GLOSSARY, skills)
    # Raises LLMConfigError when the key is missing and the mode is live or record
    LLMClient.from_env(settings.llm, call_log=MemoryCallLog())
    try:
        with connect() as conn:
            dim = store.embedding_dim(conn)
    except (RuntimeError, psycopg.OperationalError) as exc:
        raise StartupError(f"cannot reach Postgres ({exc}); run `docker compose up -d`") from exc
    except psycopg.errors.UndefinedTable as exc:
        raise StartupError("the KB is not ingested; run learning_agent.kb.ingest") from exc
    # Before loading the model (about 10 s); the embedder checks its own output against this dim
    if dim != settings.embedding.dim:
        raise StartupError("chunk.embedding does not match the model; run the ingest first")
    embedder = SentenceTransformerEmbedder(settings.embedding)

    def respond(question: str) -> Answer:
        with connect() as conn:
            llm = LLMClient.from_env(settings.llm, call_log=call_log(conn))
            return answer(
                question,
                conn=conn,
                embedder=embedder,
                glossary=glossary,
                skills=skills,
                settings=settings,
                llm=llm,
            )

    return respond


def build_tutor(settings: Settings) -> Tutor:
    """Learning sessions on the Postgres event log; the item bank is rebuilt from the templates
    (deterministic, seed 0, well under a second), so it cannot drift from the code."""
    skills = load_skills(DEFAULT_SKILLS)
    catalog = load_misconceptions(DEFAULT_MISCONCEPTIONS, skills)
    try:
        with connect() as conn:
            conn.execute("SELECT 1 FROM learning_event LIMIT 0")
    except (RuntimeError, psycopg.OperationalError) as exc:
        raise StartupError(f"cannot reach Postgres ({exc}); run `docker compose up -d`") from exc
    except psycopg.errors.UndefinedTable as exc:
        raise StartupError("no learning_event table; run learning_agent.db.migrate") from exc
    bank = build_bank(catalog, skills)
    return Tutor(bank, catalog, skills, PgEventStore(connect), settings.learner, settings.policy)
