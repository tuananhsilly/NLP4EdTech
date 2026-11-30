"""Versioned prompt files (07 §12.2): llm/prompts/<call_site>/<version>.md.

A prompt file is never edited once it has been used for recorded answers or an evaluation:
write v2 instead, so every logged `prompt_version` keeps meaning one text.
"""

import re
from pathlib import Path

from learning_agent.llm.errors import LLMConfigError
from learning_agent.llm.request import CALL_SITE_PATTERN

PROMPTS_DIR = Path(__file__).parent / "prompts"
VERSION_PATTERN = r"^v[0-9]+$"


def load_prompt(call_site: str, version: str) -> str:
    # Both patterns rule out "/" and "..", so the path cannot leave PROMPTS_DIR.
    if re.fullmatch(CALL_SITE_PATTERN, call_site) is None:
        raise ValueError(f"malformed call site: {call_site!r}")
    if re.fullmatch(VERSION_PATTERN, version) is None:
        raise ValueError(f"malformed prompt version: {version!r}")
    path = PROMPTS_DIR / call_site / f"{version}.md"
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise LLMConfigError(f"no prompt {version} for {call_site} (expected {path})") from exc
