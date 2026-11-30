"""Typed runtime settings, read from backend/config/default.yaml (or LEARNING_AGENT_CONFIG)."""

import hashlib
import os
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


class ConfigError(ValueError):
    """The config file is missing, not YAML, or does not match the settings schema."""


class EmbeddingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    dim: int = Field(gt=0)
    max_seq_length: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    device: Literal["auto", "cuda", "cpu"]
    fp16: bool
    include_section_title: bool


class ChunkingSettings(BaseModel):
    """Structural chunking of the sources (R2)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_words: int = Field(gt=0)  # theory chunk size limit; other chunk types are never split


class RetrievalSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    k: int = Field(gt=0)
    candidates_per_branch: int = Field(gt=0)
    rrf_k: int = Field(ge=0)
    tau: float = Field(ge=-1.0, le=1.0)  # on the cosine similarity of the best dense hit
    max_query_chars: int = Field(gt=0)
    dense_query: Literal["a", "b", "c"]
    expand_query: bool  # append the English glossary terms found (R5); off = R2 of 05 §2.4
    branches: Literal["hybrid", "dense", "lexical"]
    lexical_rank: Literal["ts_rank", "ts_rank_cd"]
    lexical_normalization: int = Field(ge=0, le=63)  # Postgres bit mask: 1|2|4|8|16|32

    @model_validator(mode="after")
    def _k_fits_candidates(self) -> Self:
        if self.k > self.candidates_per_branch:
            raise ValueError(f"k ({self.k}) exceeds candidates_per_branch")
        return self


class LLMSettings(BaseModel):
    """OpenAI-compatible chat endpoint (R7, 07 §12). The API key is read from LLM_API_KEY."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str = Field(pattern=r"^https?://")
    model: str = Field(min_length=1)
    temperature: float | None = Field(ge=0.0, le=2.0)  # None: the provider's default
    reasoning_effort: Literal["low", "medium", "high"] | None
    timeout_s: float = Field(gt=0)
    max_retries: int = Field(ge=0, le=5)  # retries of the SDK on 408/409/429/5xx (07 §508)
    json_mode: Literal["schema", "object"]  # response_format json_schema | json_object
    mode: Literal["live", "record", "replay"]
    replay_dir: Path  # relative paths are resolved against backend/


class ChatSettings(BaseModel):
    """Answering questions from the knowledge base (R8)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_version: str = Field(pattern=r"^v[0-9]+$")  # llm/prompts/chat.answer/<version>.md


class ApiSettings(BaseModel):
    """The HTTP server of the demo (R9)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    host: str = Field(min_length=1)  # 127.0.0.1: reachable from this machine only (no auth)
    port: int = Field(ge=1, le=65535)


class LearnerSettings(BaseModel):
    """BKT per skill and the misconception counter (M3, 05 §3.3); values are not calibrated."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    p_init: float = Field(gt=0.0, lt=1.0)  # P(L0): mastered before any evidence
    p_learn: float = Field(ge=0.0, lt=1.0)  # P(T): learns from one activity
    p_slip: float = Field(ge=0.0, lt=0.5)  # P(S): wrong although mastered
    p_guess_choice: float = Field(ge=0.0, lt=0.5)  # P(G) for multiple choice (4 options)
    p_guess_numeric: float = Field(ge=0.0, lt=0.5)  # P(G) for a typed answer
    misconception_active_at: int = Field(ge=1)  # matched this many times -> active
    misconception_resolved_after: int = Field(ge=1)  # correct answers on its skill -> resolved


class PolicySettings(BaseModel):
    """The 5-branch policy (M3, 05 §3.4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mastery_threshold: float = Field(gt=0.0, lt=1.0)
    min_evidence: int = Field(ge=1)  # below this: diagnose with multiple choice
    review_after_wrong: int = Field(ge=1)  # wrong in a row before reviewing a prerequisite


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    embedding: EmbeddingSettings
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
    llm: LLMSettings
    chat: ChatSettings
    api: ApiSettings
    learner: LearnerSettings
    policy: PolicySettings

    def config_hash(self) -> str:
        """Hash of the parsed values (not of the file text), so comments do not change it."""
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


def load_settings(path: Path | None = None) -> Settings:
    path = path or Path(os.environ.get("LEARNING_AGENT_CONFIG") or DEFAULT_CONFIG)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return Settings.model_validate(data)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
