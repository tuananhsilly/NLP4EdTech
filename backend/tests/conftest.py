"""Make backend/.env visible to tests (DATABASE_URL, HF_HOME), like `uv run --env-file .env`.

Variables already set in the environment win. Lines are KEY=VALUE; blank lines and lines starting
with "#" are ignored.

LLM_API_KEY is removed afterwards, whether it came from .env or the shell: tests must never call a
real LLM (record/replay only), so a client built in live or record mode by mistake fails with a
configuration error instead of spending quota.

With REQUIRE_ALL_TESTS=1 (set by scripts/check.sh) every skip becomes a failure. All skips in this
suite mean a missing environment (Postgres down, KB not ingested, sources or model not
downloaded), and a silent skip once hid 77 of 478 tests.
"""

import os
from collections.abc import Generator
from pathlib import Path

import pytest

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

if ENV_FILE.exists():
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())

os.environ.pop("LLM_API_KEY", None)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.skipped and os.environ.get("REQUIRE_ALL_TESTS") == "1":
        longrepr = report.longrepr
        reason = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)
        report.outcome = "failed"
        report.longrepr = f"skipped, but REQUIRE_ALL_TESTS=1: {reason}"
    return report
