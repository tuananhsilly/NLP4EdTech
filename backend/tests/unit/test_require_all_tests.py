"""REQUIRE_ALL_TESTS=1 turns every skip into a failure (scripts/check.sh sets it).

The hook lives in tests/conftest.py; each test runs it in a throwaway pytest session.
"""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"

SKIPPING = """
import pytest

@pytest.fixture
def database():
    pytest.skip("Postgres is not reachable")

def test_needs_db(database):
    pass

@pytest.mark.skipif(True, reason="model not downloaded")
def test_needs_model():
    pass

def test_plain():
    pass
"""


@pytest.fixture
def session(pytester: pytest.Pytester) -> pytest.Pytester:
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(SKIPPING)
    return pytester


def test_skips_stay_skips_by_default(
    session: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REQUIRE_ALL_TESTS", raising=False)
    session.runpytest().assert_outcomes(passed=1, skipped=2)


def test_skips_fail_when_required(
    session: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REQUIRE_ALL_TESTS", "1")
    result = session.runpytest()
    result.assert_outcomes(passed=1, errors=2)  # both skips happen in setup, so they are errors
    result.stdout.fnmatch_lines(
        ["*REQUIRE_ALL_TESTS=1*Postgres is not reachable*", "*REQUIRE_ALL_TESTS=1*model not*"]
    )
