from learning_agent.eval.candidates import review_markdown
from learning_agent.eval.configs import CONFIGS
from learning_agent.eval.gold import GoldItem, Queries
from learning_agent.kb.store import HitRow


def test_named_configs_follow_the_ablation_plan() -> None:
    # 05 §2.4: R1 dense on the original query; R2 hybrid without translation; R2' with it.
    r1, r2, r2p = CONFIGS["R1"], CONFIGS["R2"], CONFIGS["R2p"]
    assert (r1.branches, r1.expand, r1.dense_mode) == ("dense", False, "a")
    assert (r2.branches, r2.expand, r2.dense_mode) == ("hybrid", False, "a")
    assert (r2p.branches, r2p.expand, r2p.dense_mode) == ("hybrid", True, "b")
    assert {"dense_b", "dense_c", "lexical"} <= set(CONFIGS)


def row(chunk_id: str, section: str, text: str = "Some text.") -> HitRow:
    return HitRow(
        id=chunk_id,
        section_title=section,
        doc_type="theory",
        text=text,
        skills=["frac.div"],
        source_title="Prealgebra 2e",
        license="CC BY-NC-SA 4.0",
        attribution="OpenStax",
    )


ITEM = GoldItem(
    id="q01",
    split="dev",
    skill="frac.div",
    kind="definition",
    queries=Queries(vi="Số nghịch đảo là gì?", en="What is a reciprocal?"),
    relevant=("m2:def",),
)


def test_review_shows_proposed_labels_in_full_and_other_candidates_by_section() -> None:
    pool = [
        row("m2:zz", "Divide Fractions"),
        row("m2:def", "Glossary", "reciprocal: The reciprocal of a/b is b/a.\nSecond line."),
        row("m1:aa", "Multiply Fractions", "x" * 300),
        row("m2:aa", "Divide Fractions"),
    ]
    md = review_markdown([(ITEM, pool)])
    assert "## q01 (dev) · frac.div · definition" in md
    assert "- VI: Số nghịch đảo là gì?" in md and "- EN: What is a reciprocal?" in md
    proposed = md.split("### Proposed labels")[1].split("### Other candidates")[0]
    assert "[x] m2:def" in proposed and "Second line." in proposed  # full text
    others = md.split("### Other candidates")[1]
    # by module, then section, then id; never by rank
    assert others.index("m1:aa") < others.index("m2:aa") < others.index("m2:zz")
    assert "x" * 200 in others and "x" * 201 not in others  # preview only
    assert "[ ] `m2:aa`" in others


def test_review_flags_a_label_outside_the_pool() -> None:
    md = review_markdown([(ITEM, [row("m2:aa", "Divide Fractions")])])
    assert "m2:def: labelled but not in the KB" in md
