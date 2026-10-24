"""Retrieval evaluation on the gold set (R6, 05 §2.4 and §4.1 dimension 1 + H):

    uv run --env-file .env python -m learning_agent.eval.retrieval
        [--split dev|test|all] [--configs R1,R2,R2p,...] [--out eval/results]
        [--resamples 1000] [--seed 0]

For every configuration x item x language it ranks the top 20 chunks (threshold off) and
scores Recall@5, Recall@20, Hit@1 and reciprocal rank (MRR@20 when averaged), then averages
per configuration and language with bootstrap intervals over items, compares configurations
and languages on the same items, and proposes tau on the dev split, reported on the test split.
The gold set and the database are checked before the model is loaded. Every run writes
eval/results/retrieval-<UTC time>.jsonl, whose first line records commit, config hash, model,
gold file hash and seed (.claude/rules/backend.md).
"""

import argparse
import datetime
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import psycopg

from learning_agent.config import RetrievalSettings, load_settings
from learning_agent.db import connect
from learning_agent.domain import Glossary, SkillGraph, load_glossary, load_skills
from learning_agent.eval.configs import CONFIGS, EvalConfig, run_config
from learning_agent.eval.gold import DEFAULT_GOLD, GoldSet, Lang, check_gold, load_gold
from learning_agent.eval.metrics import (
    Interval,
    RefusalRates,
    TauProposal,
    bootstrap_ci,
    hit_at,
    paired_diff_ci,
    propose_tau,
    recall_at,
    reciprocal_rank,
    refusal_rates,
)
from learning_agent.kb import store
from learning_agent.kb.chunk import DEFAULT_MANIFEST, REPO_ROOT
from learning_agent.kb.embedder import Embedder, SentenceTransformerEmbedder
from learning_agent.kb.ingest import git_commit
from learning_agent.kb.manifest import load_manifest
from learning_agent.kb.retrieval import search
from learning_agent.kb.skill_map import DEFAULT_GLOSSARY, DEFAULT_SKILLS

DEFAULT_OUT = REPO_ROOT / "eval" / "results"
CUTOFF = 20  # ranking depth: Recall@20 and MRR@20
METRICS = {"recall5": "R@5", "recall20": "R@20", "hit1": "Hit@1", "rr": "MRR@20"}
COMPARED = ("rr", "recall5")
Split = Literal["dev", "test", "all"]
LANGS: tuple[Lang, Lang] = ("vi", "en")


@dataclass(frozen=True)
class QueryRecord:
    config: str
    item: str
    split: str
    lang: Lang
    query: str
    ranked: list[str]  # top CUTOFF chunk ids
    relevant_ranks: dict[str, int | None]  # rank of each labelled chunk, None beyond CUTOFF
    recall5: float
    recall20: float
    hit1: float
    rr: float
    top_cosine: float | None


@dataclass(frozen=True)
class SummaryRow:
    config: str
    lang: str  # vi | en | all (the mean of both languages per item)
    n_items: int
    metrics: dict[str, Interval]


@dataclass(frozen=True)
class Comparison:
    label: str  # "R2p - R1 (all)" or "R1 vi - en"
    metric: str
    diff: Interval


@dataclass(frozen=True)
class ThresholdReport:
    config_tau: float
    dev_in_scope: list[float]
    dev_out_of_scope: list[float]
    test_in_scope: list[float]
    test_out_of_scope: list[float]
    proposal: TauProposal | None  # from dev
    test_at_proposal: RefusalRates | None
    test_at_config: RefusalRates | None


def evaluate(
    conn: store.Connection,
    embedder: Embedder,
    glossary: Glossary,
    skills: SkillGraph,
    settings: RetrievalSettings,
    gold: GoldSet,
    configs: Sequence[EvalConfig],
    *,
    split: Split,
) -> list[QueryRecord]:
    items = [it for it in gold.items if split == "all" or it.split == split]
    records: list[QueryRecord] = []
    for config in configs:
        for it in items:
            for lang in LANGS:
                query = it.queries.vi if lang == "vi" else it.queries.en
                result = run_config(
                    conn, embedder, glossary, skills, settings, config, query, k=CUTOFF
                )
                ranked = [hit.chunk_id for hit in result.hits]
                position = {chunk_id: rank for rank, chunk_id in enumerate(ranked, start=1)}
                records.append(
                    QueryRecord(
                        config=config.name,
                        item=it.id,
                        split=it.split,
                        lang=lang,
                        query=query,
                        ranked=ranked,
                        relevant_ranks={c: position.get(c) for c in it.relevant},
                        recall5=recall_at(ranked, it.relevant, 5),
                        recall20=recall_at(ranked, it.relevant, CUTOFF),
                        hit1=hit_at(ranked, it.relevant, 1),
                        rr=reciprocal_rank(ranked, it.relevant, CUTOFF),
                        top_cosine=result.top_cosine,
                    )
                )
    return records


def _per_item(
    records: Sequence[QueryRecord], config: str, lang: str, metric: str
) -> dict[str, float]:
    """One value per item: the query's value, or for "all" the mean of its two languages."""
    values: dict[str, list[float]] = {}
    for r in records:
        if r.config == config and lang in (r.lang, "all"):
            values.setdefault(r.item, []).append(getattr(r, metric))
    return {item: sum(v) / len(v) for item, v in values.items()}


def summarize(records: Sequence[QueryRecord], *, resamples: int, seed: int) -> list[SummaryRow]:
    rows: list[SummaryRow] = []
    for config in dict.fromkeys(r.config for r in records):
        for lang in (*LANGS, "all"):
            metrics = {
                m: bootstrap_ci(
                    list(_per_item(records, config, lang, m).values()),
                    resamples=resamples,
                    seed=seed,
                )
                for m in METRICS
            }
            n = len(_per_item(records, config, lang, "rr"))
            rows.append(SummaryRow(config, lang, n, metrics))
    return rows


def _paired(a: dict[str, float], b: dict[str, float]) -> tuple[list[float], list[float]]:
    items = sorted(a.keys() & b.keys())
    return [a[i] for i in items], [b[i] for i in items]


def compare(
    records: Sequence[QueryRecord],
    pairs: Sequence[tuple[str, str]],
    *,
    resamples: int,
    seed: int,
) -> list[Comparison]:
    """Paired differences on the same items: configuration pairs, and Vietnamese vs English."""
    present = set(r.config for r in records)
    out: list[Comparison] = []
    for a, b in pairs:
        if a in present and b in present:
            for m in COMPARED:
                x, y = _paired(_per_item(records, a, "all", m), _per_item(records, b, "all", m))
                diff = paired_diff_ci(x, y, resamples=resamples, seed=seed)
                out.append(Comparison(f"{a} - {b} (all)", m, diff))
    for config in dict.fromkeys(r.config for r in records):
        for m in COMPARED:
            x, y = _paired(_per_item(records, config, "vi", m), _per_item(records, config, "en", m))
            out.append(
                Comparison(
                    f"{config} vi - en", m, paired_diff_ci(x, y, resamples=resamples, seed=seed)
                )
            )
    return out


def threshold_report(
    conn: store.Connection,
    embedder: Embedder,
    glossary: Glossary,
    skills: SkillGraph,
    settings: RetrievalSettings,
    gold: GoldSet,
) -> ThresholdReport:
    """Best dense cosines with the default configuration; tau proposed on dev, measured on test."""

    def cosine(text: str) -> float:
        result = search(
            conn, embedder, glossary, skills, settings, text, k=1, apply_threshold=False
        )
        return -1.0 if result.top_cosine is None else result.top_cosine

    def in_scope(split: str) -> list[float]:
        return [
            cosine(q)
            for it in gold.items
            if it.split == split
            for q in (it.queries.vi, it.queries.en)
        ]

    def out_of_scope(split: str) -> list[float]:
        return [cosine(o.query) for o in gold.out_of_scope if o.split == split]

    dev_in, dev_out, test_in, test_out = (
        in_scope("dev"),
        out_of_scope("dev"),
        in_scope("test"),
        out_of_scope("test"),
    )
    proposal = propose_tau(dev_in, dev_out) if dev_in and dev_out else None
    has_test = bool(test_in and test_out)
    return ThresholdReport(
        config_tau=settings.tau,
        dev_in_scope=dev_in,
        dev_out_of_scope=dev_out,
        test_in_scope=test_in,
        test_out_of_scope=test_out,
        proposal=proposal,
        test_at_proposal=refusal_rates(test_in, test_out, proposal.tau)
        if proposal and has_test
        else None,
        test_at_config=refusal_rates(test_in, test_out, settings.tau) if has_test else None,
    )


def _rates(rates: RefusalRates | None) -> dict[str, float] | None:
    return None if rates is None else {**asdict(rates), "balanced": rates.balanced}


def _line(kind: str, data: Mapping[str, object]) -> dict[str, object]:
    return {"type": kind, **data}


def write_results(
    out_dir: Path,
    meta: dict[str, object],
    records: Sequence[QueryRecord],
    summary: Sequence[SummaryRow],
    comparisons: Sequence[Comparison],
    tau: ThresholdReport,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"retrieval-{stamp}.jsonl"
    lines = [_line("meta", meta)]
    lines += [_line("query", asdict(r)) for r in records]
    lines += [_line("summary", asdict(row)) for row in summary]
    lines += [_line("comparison", asdict(c)) for c in comparisons]
    lines.append(
        {
            "type": "tau",
            **asdict(tau),
            "proposal": None
            if tau.proposal is None
            else {"tau": tau.proposal.tau, **(_rates(tau.proposal.rates) or {})},
            "test_at_proposal": _rates(tau.test_at_proposal),
            "test_at_config": _rates(tau.test_at_config),
        }
    )
    path.write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8"
    )
    return path


def _ci(i: Interval) -> str:
    return f"{i.mean:.2f} [{i.low:.2f}, {i.high:.2f}]"


def format_report(
    summary: Sequence[SummaryRow], comparisons: Sequence[Comparison], tau: ThresholdReport
) -> str:
    header = f"{'config':8} {'lang':4} {'n':>2}  " + "  ".join(
        f"{label:17}" for label in METRICS.values()
    )
    lines = [header]
    for row in summary:
        cells = "  ".join(f"{_ci(row.metrics[m]):17}" for m in METRICS)
        lines.append(f"{row.config:8} {row.lang:4} {row.n_items:>2}  {cells}")
    lines += ["", "paired differences (mean [95% CI] over items):"]
    lines += [f"  {c.label:22} {METRICS[c.metric]:7} {_ci(c.diff)}" for c in comparisons]
    lines += ["", f"threshold (config tau {tau.config_tau:.3f}):"]
    if tau.proposal is not None:
        r = tau.proposal.rates
        lines.append(
            f"  proposed on dev: tau {tau.proposal.tau:.3f} "
            f"(answered {r.answered:.2f}, refused {r.refused:.2f})"
        )
    for name, rates in (
        ("test at proposed", tau.test_at_proposal),
        ("test at config", tau.test_at_config),
    ):
        if rates is not None:
            lines.append(
                f"  {name}: answered {rates.answered:.2f} in-scope, refused {rates.refused:.2f} "
                f"out-of-scope (balanced {rates.balanced:.2f})"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the gold set.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated names")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    names = [n for n in args.configs.split(",") if n]
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        parser.error(f"unknown configs {unknown}; known: {', '.join(CONFIGS)}")

    started_at = datetime.datetime.now(datetime.UTC)
    settings = load_settings()
    skills = load_skills(DEFAULT_SKILLS)
    glossary = load_glossary(DEFAULT_GLOSSARY, skills)
    gold = load_gold(args.gold)
    try:
        conn = connect()
    except psycopg.OperationalError as e:
        print(f"cannot reach Postgres ({e}); run `docker compose up -d`", file=sys.stderr)
        return 1
    with conn:
        errors = check_gold(
            gold,
            skills=skills,
            glossary=glossary,
            source_commit=load_manifest(DEFAULT_MANIFEST).sources[0].commit,
            existing_ids=store.chunk_ids(conn),
        )
        if errors:
            print(f"{args.gold}: the gold set is not usable:", file=sys.stderr)
            for error in errors:
                print(f"  {error}", file=sys.stderr)
            return 1
        embedder = SentenceTransformerEmbedder(settings.embedding)
        configs = [CONFIGS[n] for n in names]
        records = evaluate(
            conn, embedder, glossary, skills, settings.retrieval, gold, configs, split=args.split
        )
        tau = threshold_report(conn, embedder, glossary, skills, settings.retrieval, gold)

    summary = summarize(records, resamples=args.resamples, seed=args.seed)
    comparisons = compare(
        records,
        [("R2p", "R1"), ("R2p", "R2"), ("R2", "R1")],
        resamples=args.resamples,
        seed=args.seed,
    )
    commit = git_commit()
    info = embedder.info
    meta: dict[str, object] = {
        "started_at": started_at.isoformat(),
        "git_commit": commit,
        "config_hash": settings.config_hash(),
        "embedding": {
            "model_id": info.model_id,
            "revision": info.revision,
            "device": info.device,
            "dtype": info.dtype,
        },
        "gold": {
            "path": str(args.gold),
            "sha256": hashlib.sha256(args.gold.read_bytes()).hexdigest(),
        },
        "split": args.split,
        "configs": names,
        "cutoff": CUTOFF,
        "bootstrap": {"resamples": args.resamples, "seed": args.seed},
    }
    path = write_results(args.out, meta, records, summary, comparisons, tau)
    n_items = len({r.item for r in records})
    config_hash = settings.config_hash()[:12]
    print(f"split {args.split} · {n_items} items · commit {commit} · config {config_hash}")
    print(format_report(summary, comparisons, tau))
    print(f"\nwrote {path}")
    if commit is None or commit.endswith("-dirty"):
        print(
            "warning: uncommitted changes; numbers for the report need a clean tree",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
