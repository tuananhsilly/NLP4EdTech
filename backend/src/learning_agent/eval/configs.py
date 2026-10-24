"""Named retrieval configurations of the ablation (05 §2.4, R6).

These define the experiment, so they live in code (versioned by the git commit that every
evaluation run records), not in config/default.yaml, which holds the runtime defaults.
"""

from dataclasses import dataclass

from learning_agent.config import RetrievalSettings
from learning_agent.domain import Glossary, SkillGraph
from learning_agent.kb import store
from learning_agent.kb.embedder import Embedder
from learning_agent.kb.query import DenseMode
from learning_agent.kb.retrieval import Branches, SearchResult, search


@dataclass(frozen=True)
class EvalConfig:
    name: str
    branches: Branches
    expand: bool
    dense_mode: DenseMode
    description: str


CONFIGS: dict[str, EvalConfig] = {
    c.name: c
    for c in [
        EvalConfig("R1", "dense", False, "a", "dense, original question (05 §2.4 R1)"),
        EvalConfig("R2", "hybrid", False, "a", "hybrid, no query translation (R2)"),
        EvalConfig("R2p", "hybrid", True, "b", "hybrid + glossary expansion (R2', default)"),
        EvalConfig("dense_b", "dense", True, "b", "dense, question + English terms"),
        EvalConfig("dense_c", "dense", True, "c", "dense, English terms only"),
        EvalConfig("lexical", "lexical", True, "b", "full text only, expanded question"),
    ]
}


def run_config(
    conn: store.Connection,
    embedder: Embedder,
    glossary: Glossary,
    skills: SkillGraph,
    settings: RetrievalSettings,
    config: EvalConfig,
    text: str,
    *,
    k: int,
) -> SearchResult:
    """The top k of `config` for `text`, threshold off (ranking is measured apart from refusal)."""
    return search(
        conn,
        embedder,
        glossary,
        skills,
        settings,
        text,
        k=k,
        branches=config.branches,
        expand=config.expand,
        dense_mode=config.dense_mode,
        apply_threshold=False,
    )
