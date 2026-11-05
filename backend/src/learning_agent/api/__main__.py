"""Run the demo server (R9):

    uv run --env-file .env python -m learning_agent.api

Loads the embedding model before listening (about 10 s), then serves on `api.host:api.port`
from the config, with the built frontend (frontend/dist) at /. Each answered question calls the
LLM for real unless `llm.mode` is replay.
"""

import sys

import uvicorn

from learning_agent.config import load_settings
from learning_agent.llm.errors import LLMConfigError

from . import FRONTEND_DIR
from .app import create_app
from .runtime import StartupError, build_responder, ping_db


def main() -> int:
    settings = load_settings()
    try:
        responder = build_responder(settings)
    except (StartupError, LLMConfigError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    app = create_app(responder, ping_db=ping_db, static_dir=FRONTEND_DIR / "dist")
    uvicorn.run(app, host=settings.api.host, port=settings.api.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
