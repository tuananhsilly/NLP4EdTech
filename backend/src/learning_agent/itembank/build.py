"""Build the item bank from the templates, validate it and print statistics (M2):

uv run python -m learning_agent.itembank.build [--seed 0] [--out data/itembank/bank.json]
"""

import argparse
from collections import Counter
from pathlib import Path

from learning_agent.domain import load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.domain.skills import DEFAULT_SKILLS
from learning_agent.itembank import DEFAULT_BANK, build_bank, save_bank
from learning_agent.spec.schema import MultipleChoiceSpec


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_BANK)
    args = parser.parse_args(argv)
    skills = load_skills(DEFAULT_SKILLS)
    catalog = load_misconceptions(DEFAULT_MISCONCEPTIONS, skills)
    bank = build_bank(catalog, skills, seed=args.seed)
    by_type = Counter(spec.type for spec in bank)
    by_skill = Counter(s for spec in bank for s in spec.skill_ids)
    tagged = Counter(
        m
        for spec in bank
        if isinstance(spec, MultipleChoiceSpec)
        for m in spec.answer_key.option_misconception.values()
    )
    print(f"{len(bank)} specs, all pass validator L1–L3")
    print("by type:", dict(by_type))
    print("by skill:", dict(by_skill))
    print(f"misconceptions used as distractors: {len(tagged)}/{len(catalog)}", dict(tagged))
    save_bank(bank, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
