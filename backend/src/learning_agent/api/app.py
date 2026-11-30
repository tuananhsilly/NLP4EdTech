"""The FastAPI app of the M6a demo (R9): ask a question, check the database.

`create_app` takes the answering function as a parameter, so tests run the HTTP layer with a
fake one (no database, GPU or LLM); `api.runtime` builds the real one. `/api/ask` is specific
to M6a: M8 replaces it with `/api/sessions/{id}/messages` (07 §13).

Refusals and fallbacks are answers, not errors: they come back with status 200, and only a
malformed request (422) or an unreachable database (503) is an HTTP error.

The built frontend (`npm run build`) is served at / next to the API. Every response carries a
Content-Security-Policy that only allows this origin: React already renders server strings as
text, and the policy keeps a missed injection from loading or running anything else. The
Swagger pages are off, since they load their scripts from a CDN.
"""

import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from learning_agent.api.schemas import (
    AskRequest,
    AskResponse,
    Health,
    ResponseRequest,
    StartRequest,
    to_response,
)
from learning_agent.chat.answer import Answer
from learning_agent.orchestrator import (
    ActivityClosed,
    SessionNotFound,
    SessionView,
    SkillInfo,
    Tutor,
    UnknownSkill,
)

type Responder = Callable[[str], Answer]

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
}
NO_BUILD = "The frontend is not built: run `npm install && npm run build` in frontend/.\n"


def create_app(
    responder: Responder,
    *,
    ping_db: Callable[[], bool],
    static_dir: Path | None = None,
    tutor: Tutor | None = None,
) -> FastAPI:
    """`tutor` serves the learning sessions (M4); without it their endpoints answer 503."""
    app = FastAPI(title="Learning agent demo", version="0.2.0", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    # One embedding model on a 4 GB GPU and one demo user: answer one question at a time.
    # The endpoints are plain functions, so FastAPI runs them in worker threads.
    one_at_a_time = threading.Lock()

    @app.post("/api/ask")
    def ask(request: AskRequest) -> AskResponse:
        with one_at_a_time:
            start = time.perf_counter()
            try:
                answer = responder(request.question)
            except psycopg.OperationalError as exc:
                raise HTTPException(503, "the database is not reachable") from exc
            latency_ms = round((time.perf_counter() - start) * 1000)
        return to_response(answer, latency_ms)

    def _tutor() -> Tutor:
        if tutor is None:
            raise HTTPException(503, "learning sessions are not available")
        return tutor

    def _session_call(call: Callable[[], SessionView]) -> SessionView:
        try:
            return call()
        except SessionNotFound as exc:
            raise HTTPException(404, "no such session") from exc
        except ActivityClosed as exc:
            raise HTTPException(409, str(exc)) from exc
        except UnknownSkill as exc:
            raise HTTPException(422, f"no activities for skill {exc}") from exc
        except psycopg.OperationalError as exc:
            raise HTTPException(503, "the database is not reachable") from exc

    # Learning sessions (M4, 07 §13): every response carries a PublicSpec, never an answer key
    @app.get("/api/curriculum")
    def curriculum() -> list[SkillInfo]:
        return _tutor().curriculum()

    @app.post("/api/sessions")
    def start_session(request: StartRequest | None = None) -> SessionView:
        t = _tutor()
        skill_id = request.skill_id if request else None
        return _session_call(lambda: t.start(skill_id))

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> SessionView:
        t = _tutor()
        return _session_call(lambda: t.current(session_id))

    @app.post("/api/sessions/{session_id}/responses")
    def respond(session_id: str, request: ResponseRequest) -> SessionView:
        t = _tutor()
        return _session_call(lambda: t.respond(session_id, request.activity_id, request.answer))

    @app.get("/api/health")
    def health() -> Health:
        return Health(db=ping_db())

    # Mounted after the API routes, which therefore take precedence over files of the same path
    if static_dir is not None and static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
    else:

        @app.get("/", include_in_schema=False)
        def no_build() -> PlainTextResponse:
            return PlainTextResponse(NO_BUILD, status_code=404)

    return app
