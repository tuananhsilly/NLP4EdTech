from datetime import UTC, datetime
from pathlib import Path

import pytest

from learning_agent.llm.errors import LLMOutputInvalid
from learning_agent.llm.replay import Recorded, ReplayStore

HASH = "ab" * 32
OTHER_HASH = "cd" * 32


def recorded(input_hash: str = HASH) -> Recorded:
    return Recorded(
        input_hash=input_hash,
        call_site="chat.answer",
        prompt_version="v1",
        model="gemini-test",
        recorded_at=datetime(2026, 10, 24, tzinfo=UTC),
        content='{"text_vi": "Chia cả tử và mẫu cho 2.", "citations": [1]}',
        tokens_in=120,
        tokens_out=None,
    )


def test_saved_response_loads_back_unchanged(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    path = store.save(recorded())
    assert path == tmp_path / "chat.answer" / f"{HASH}.json"
    assert store.load("chat.answer", HASH) == recorded()
    assert "Chia cả tử" in path.read_text(encoding="utf-8")  # readable, not \u-escaped


def test_missing_response_is_none(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    store.save(recorded())
    assert store.load("chat.answer", OTHER_HASH) is None
    assert store.load("chat.route", HASH) is None


def test_broken_fixture_is_an_error_not_a_miss(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    path = store.save(recorded())
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(LLMOutputInvalid, match="unreadable"):
        store.load("chat.answer", HASH)


def test_fixture_under_another_hash_is_rejected(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    store.save(recorded()).rename(store.path("chat.answer", OTHER_HASH))
    with pytest.raises(LLMOutputInvalid, match="another request"):
        store.load("chat.answer", OTHER_HASH)


@pytest.mark.parametrize(
    ("call_site", "input_hash"),
    [("../outside", HASH), ("chat/answer", HASH), ("chat.answer", "../" + HASH[3:]), ("x", "AB")],
)
def test_paths_cannot_leave_the_root(tmp_path: Path, call_site: str, input_hash: str) -> None:
    with pytest.raises(ValueError, match="malformed"):
        ReplayStore(tmp_path).path(call_site, input_hash)
