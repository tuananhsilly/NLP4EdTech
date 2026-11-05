"""Command-line options of `python -m learning_agent.api`."""

import pytest

from learning_agent.api.__main__ import settings_from_args
from learning_agent.config import DEFAULT_CONFIG, load_settings

DEFAULT = load_settings(DEFAULT_CONFIG)


def test_by_default_the_config_is_used_as_is() -> None:
    assert settings_from_args([]) == DEFAULT
    assert DEFAULT.llm.mode == "live"


def test_replay_changes_the_llm_mode_only() -> None:
    # Same retrieval, prompt and model as live, so the request hashes match the recordings
    replay = settings_from_args(["--replay"])
    assert replay.llm.mode == "replay"
    assert replay.model_copy(update={"llm": DEFAULT.llm}) == DEFAULT


def test_unknown_options_are_rejected() -> None:
    with pytest.raises(SystemExit):
        settings_from_args(["--offline"])
