import pytest

from learning_agent.eval.metrics import (
    bootstrap_ci,
    hit_at,
    paired_diff_ci,
    propose_tau,
    recall_at,
    reciprocal_rank,
    refusal_rates,
)

RANKED = ["x", "a", "y", "b", "z"]


# --- per-query metrics -------------------------------------------------------------------


def test_recall_counts_the_share_of_relevant_chunks_retrieved() -> None:
    assert recall_at(RANKED, {"a", "b"}, 1) == 0.0
    assert recall_at(RANKED, {"a", "b"}, 2) == 0.5
    assert recall_at(RANKED, {"a", "b"}, 5) == 1.0
    assert recall_at(RANKED, {"a", "missing"}, 5) == 0.5


def test_hit_is_whether_any_relevant_chunk_is_in_the_top_k() -> None:
    assert hit_at(RANKED, {"a"}, 1) == 0.0
    assert hit_at(RANKED, {"a"}, 2) == 1.0


def test_reciprocal_rank_uses_the_first_relevant_chunk() -> None:
    assert reciprocal_rank(RANKED, {"b", "a"}) == pytest.approx(1 / 2)
    assert reciprocal_rank(RANKED, {"missing"}) == 0.0


def test_reciprocal_rank_stops_at_the_cutoff() -> None:
    ranked = [f"c{i}" for i in range(1, 22)]  # c20 is rank 20, c21 rank 21
    assert reciprocal_rank(ranked, {"c20"}, cutoff=20) == pytest.approx(1 / 20)
    assert reciprocal_rank(ranked, {"c21"}, cutoff=20) == 0.0


def test_metrics_need_at_least_one_relevant_chunk() -> None:
    with pytest.raises(ValueError):
        recall_at(RANKED, set(), 5)


# --- bootstrap ---------------------------------------------------------------------------


def test_bootstrap_is_reproducible_and_brackets_the_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.5, 1.0]
    first = bootstrap_ci(values, resamples=1000, seed=7)
    assert first == bootstrap_ci(values, resamples=1000, seed=7)
    assert first.mean == pytest.approx(0.7)
    assert 0.0 <= first.low < first.mean < first.high <= 1.0


def test_bootstrap_of_constant_values_has_no_width() -> None:
    interval = bootstrap_ci([0.4, 0.4, 0.4], resamples=200, seed=1)
    assert (interval.low, interval.mean, interval.high) == pytest.approx((0.4, 0.4, 0.4))


def test_paired_difference_of_identical_systems_is_zero() -> None:
    a = [0.2, 0.9, 0.5, 1.0]
    assert paired_diff_ci(a, a, resamples=500, seed=3).high == 0.0


def test_paired_difference_resamples_items_together() -> None:
    # b is a plus 0.1 on every item: every resample sees exactly the same difference.
    a = [0.1, 0.5, 0.3, 0.8]
    diff = paired_diff_ci([x + 0.1 for x in a], a, resamples=500, seed=3)
    assert (diff.low, diff.mean, diff.high) == pytest.approx((0.1, 0.1, 0.1))


def test_paired_difference_needs_equal_lengths() -> None:
    with pytest.raises(ValueError):
        paired_diff_ci([0.1], [0.1, 0.2], resamples=10, seed=0)


# --- threshold ---------------------------------------------------------------------------


def test_refusal_rates_answer_at_or_above_tau() -> None:
    rates = refusal_rates([0.6, 0.5, 0.4], [0.3, 0.5], tau=0.5)
    assert rates.answered == pytest.approx(2 / 3)  # 0.6 and 0.5 (>= tau)
    assert rates.refused == pytest.approx(1 / 2)  # 0.3 (< tau)
    assert rates.balanced == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_separable_scores_give_the_midpoint_of_the_gap() -> None:
    proposal = propose_tau([0.593, 0.7, 0.8], [0.29, 0.532])
    assert proposal.tau == pytest.approx((0.532 + 0.593) / 2)
    assert (proposal.rates.answered, proposal.rates.refused) == (1.0, 1.0)


def test_overlapping_scores_maximise_balanced_accuracy() -> None:
    # in 0.5 0.7 0.9 / out 0.2 0.6; candidates are the midpoints of the sorted scores:
    # 0.35 -> (3/3 + 1/2) / 2 = 0.75   0.55 -> (2/3 + 1/2) / 2 = 0.583
    # 0.65 -> (2/3 + 2/2) / 2 = 0.833  0.80 -> (1/3 + 2/2) / 2 = 0.667
    proposal = propose_tau([0.5, 0.7, 0.9], [0.2, 0.6])
    assert proposal.tau == pytest.approx(0.65)
    assert proposal.rates.balanced == pytest.approx((2 / 3 + 1) / 2)


def test_ties_take_the_strictest_threshold() -> None:
    # in 0.5 0.8 / out 0.4 0.6: 0.45 -> 0.75, 0.55 -> 0.5, 0.70 -> 0.75. The middle of the two
    # optimal candidates (0.575) would score 0.5, so the higher (safer) optimum is chosen.
    proposal = propose_tau([0.5, 0.8], [0.4, 0.6])
    assert proposal.tau == pytest.approx(0.7)
    assert proposal.rates.balanced == pytest.approx(0.75)


def test_identical_scores_cannot_be_separated() -> None:
    proposal = propose_tau([0.5], [0.5])
    assert proposal.tau == 0.5
    assert proposal.rates.balanced == pytest.approx(0.5)


def test_tau_needs_both_kinds_of_question() -> None:
    with pytest.raises(ValueError):
        propose_tau([0.5], [])
