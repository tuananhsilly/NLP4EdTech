"""Make backend/.env visible to tests (DATABASE_URL, HF_HOME), like `uv run --env-file .env`.

Variables already set in the environment win. Lines are KEY=VALUE; blank lines and lines starting
with "#" are ignored.

LLM_API_KEY is removed afterwards, whether it came from .env or the shell: tests must never call a
real LLM (record/replay only), so a client built in live or record mode by mistake fails with a
configuration error instead of spending quota.
"""

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

if ENV_FILE.exists():
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())

os.environ.pop("LLM_API_KEY", None)
