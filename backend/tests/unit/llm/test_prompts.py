import pytest

from learning_agent.config import DEFAULT_CONFIG, load_settings
from learning_agent.llm.errors import LLMConfigError
from learning_agent.llm.prompts import load_prompt


def test_the_configured_chat_prompt_exists() -> None:
    version = load_settings(DEFAULT_CONFIG).chat.prompt_version
    text = load_prompt("chat.answer", version)
    assert "<sources>" in text and "[n]" in text and "answerable" in text


def test_a_missing_version_is_a_configuration_error() -> None:
    with pytest.raises(LLMConfigError, match="no prompt v999 for chat.answer"):
        load_prompt("chat.answer", "v999")


@pytest.mark.parametrize(
    ("call_site", "version"), [("../llm", "v1"), ("chat.answer", "../v1"), ("chat.answer", "1")]
)
def test_names_cannot_leave_the_prompt_directory(call_site: str, version: str) -> None:
    with pytest.raises(ValueError, match="malformed"):
        load_prompt(call_site, version)
