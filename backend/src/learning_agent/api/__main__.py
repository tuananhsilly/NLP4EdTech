"""Run the demo server (R9):

    uv run --env-file .env python -m learning_agent.api [--replay]

Loads the embedding model before listening (about 10 s), then serves on `api.host:api.port`
from the config, with the built frontend (frontend/dist) at /. Each answered question calls the
LLM for real unless `llm.mode` is replay.

--replay (R10) is the offline demo: answers come only from the recordings in `llm.replay_dir`,
so a question that was never recorded gets the `llm_error` fallback. Nothing else changes, so
the requests hash exactly as in live mode.
"""

import argparse
import sys

import uvicorn

from learning_agent.config import Settings, load_settings
from learning_agent.llm.errors import LLMConfigError

from . import FRONTEND_DIR
from .app import create_app
from .runtime import StartupError, build_responder, build_tutor, ping_db


def settings_from_args(argv: list[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(description="Serve the M6a demo: API and built frontend.")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="answer from recorded LLM answers only (offline demo, no API key needed)",
    )
    args = parser.parse_args(argv)
    settings = load_settings()
    if args.replay:
        llm = settings.llm.model_copy(update={"mode": "replay"})
        settings = settings.model_copy(update={"llm": llm})
    return settings


def main(argv: list[str] | None = None) -> int:
    settings = settings_from_args(argv)
    try:
        tutor = build_tutor(settings)
        responder = build_responder(settings)
    except (StartupError, LLMConfigError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if settings.llm.mode == "replay":
        print("replay mode: only recorded questions are answered", file=sys.stderr)
    app = create_app(responder, ping_db=ping_db, static_dir=FRONTEND_DIR / "dist", tutor=tutor)
    uvicorn.run(app, host=settings.api.host, port=settings.api.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
