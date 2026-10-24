import pytest

from learning_agent.eval.gold import Lang
from learning_agent.eval.retrieval import QueryRecord, compare, summarize


def record(config: str, item: str, lang: Lang, rr: float) -> QueryRecord:
    return QueryRecord(
        config=config,
        item=item,
        split="test",
        lang=lang,
        query="q",
        ranked=[],
        relevant_ranks={},
        recall5=rr,
        recall20=rr,
        hit1=rr,
        rr=rr,
        top_cosine=None,
    )


# q01: Vietnamese misses (0), English finds it first (1); q02: both 0.5.
RECORDS = [
    record("R1", "q01", "vi", 0.0),
    record("R1", "q01", "en", 1.0),
    record("R1", "q02", "vi", 0.5),
    record("R1", "q02", "en", 0.5),
    record("R2p", "q01", "vi", 1.0),
    record("R2p", "q01", "en", 1.0),
    record("R2p", "q02", "vi", 0.5),
    record("R2p", "q02", "en", 1.0),
]


def test_all_languages_average_both_queries_of_an_item() -> None:
    rows = {(r.config, r.lang): r for r in summarize(RECORDS, resamples=100, seed=0)}
    assert rows["R1", "vi"].metrics["rr"].mean == pytest.approx(0.25)
    assert rows["R1", "en"].metrics["rr"].mean == pytest.approx(0.75)
    assert rows["R1", "all"].metrics["rr"].mean == pytest.approx(0.5)  # (0.5 + 0.5) / 2
    assert rows["R1", "all"].n_items == 2


def test_comparisons_pair_the_same_items() -> None:
    diffs = {
        (c.label, c.metric): c.diff
        for c in compare(RECORDS, [("R2p", "R1")], resamples=100, seed=0)
    }
    # R2p all = (1, 0.75), R1 all = (0.5, 0.5): mean difference (0.5 + 0.25) / 2
    assert diffs["R2p - R1 (all)", "rr"].mean == pytest.approx(0.375)
    assert diffs["R1 vi - en", "rr"].mean == pytest.approx(-0.5)  # (-1 + 0) / 2
