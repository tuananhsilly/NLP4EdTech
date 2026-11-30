"""Retrieval metrics, bootstrap confidence intervals and threshold choice (R6, 05 §4.1, §4.5).

Pure functions on plain lists, standard library only. Labels are binary (R6-D7): a chunk is
relevant to a question or it is not.

Bootstrap resamples *items* (one question in two languages), not queries: the Vietnamese and
English versions of an item share their relevant chunks and their difficulty, so they are not
independent observations. Callers pass one value per item.
"""

import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class RefusalRates:
    answered: float  # share of in-scope questions answered (best cosine >= tau)
    refused: float  # share of out-of-scope questions refused (best cosine < tau)

    @property
    def balanced(self) -> float:
        return (self.answered + self.refused) / 2


@dataclass(frozen=True)
class TauProposal:
    tau: float
    rates: RefusalRates


def _check_relevant(relevant: Collection[str]) -> None:
    if not relevant:
        raise ValueError("a query needs at least one relevant chunk")


def recall_at(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Share of the relevant chunks found in the top k."""
    _check_relevant(relevant)
    wanted = set(relevant)
    return len(wanted.intersection(ranked[:k])) / len(wanted)


def hit_at(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """1.0 if any relevant chunk is in the top k, else 0.0."""
    _check_relevant(relevant)
    return 1.0 if any(chunk_id in relevant for chunk_id in ranked[:k]) else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str], cutoff: int = 20) -> float:
    """1 / rank of the first relevant chunk within `cutoff`; 0.0 if there is none."""
    _check_relevant(relevant)
    for rank, chunk_id in enumerate(ranked[:cutoff], start=1):
        if chunk_id in relevant:
            return 1 / rank
    return 0.0


def bootstrap_ci(
    per_item: Sequence[float], *, resamples: int, seed: int, level: float = 0.95
) -> Interval:
    """Mean of `per_item` with a percentile bootstrap interval (resampling with replacement)."""
    n = len(per_item)
    if n == 0:
        raise ValueError("no values")
    rng = random.Random(seed)
    means = sorted(sum(per_item[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1 - level) / 2
    low = means[int(tail * resamples)]
    high = means[min(resamples - 1, int((1 - tail) * resamples))]
    return Interval(sum(per_item) / n, low, high)


def paired_diff_ci(
    a: Sequence[float], b: Sequence[float], *, resamples: int, seed: int, level: float = 0.95
) -> Interval:
    """Mean of a - b over the same items, with a bootstrap interval of that difference.

    Resampling the per-item differences resamples the items of a and b together.
    """
    if len(a) != len(b):
        raise ValueError(f"paired values differ in length: {len(a)} and {len(b)}")
    return bootstrap_ci(
        [x - y for x, y in zip(a, b, strict=True)], resamples=resamples, seed=seed, level=level
    )


def refusal_rates(
    in_scope: Sequence[float], out_of_scope: Sequence[float], tau: float
) -> RefusalRates:
    """Rates at `tau`, from the best dense cosine of each question (search refuses below tau)."""
    if not in_scope or not out_of_scope:
        raise ValueError("need in-scope and out-of-scope questions")
    return RefusalRates(
        answered=sum(c >= tau for c in in_scope) / len(in_scope),
        refused=sum(c < tau for c in out_of_scope) / len(out_of_scope),
    )


def propose_tau(in_scope: Sequence[float], out_of_scope: Sequence[float]) -> TauProposal:
    """The threshold with the best balanced accuracy, among the midpoints of the sorted scores.

    When the two groups are separable this is the midpoint of the gap between them. Ties go to
    the highest optimal threshold: refusing a valid question is safer than answering one the
    knowledge base does not cover.
    """
    scores = sorted(set(in_scope) | set(out_of_scope))
    candidates = [(lo + hi) / 2 for lo, hi in zip(scores, scores[1:], strict=False)] or scores
    proposals = [TauProposal(t, refusal_rates(in_scope, out_of_scope, t)) for t in candidates]
    best = max(p.rates.balanced for p in proposals)
    return max((p for p in proposals if p.rates.balanced == best), key=lambda p: p.tau)
