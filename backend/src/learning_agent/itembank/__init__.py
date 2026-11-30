"""Bank of validated activities (M2/M3): built from templates, read by the policy's item picker."""

import json
import random
from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import TypeAdapter

from learning_agent.domain import MisconceptionCatalog, SkillGraph
from learning_agent.spec.schema import ActivitySpec
from learning_agent.spec.templates import TEMPLATES, generate
from learning_agent.spec.templates_more import MORE_TEMPLATES, generate_more
from learning_agent.spec.validator import validate

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_BANK = REPO_ROOT / "data" / "itembank" / "bank.json"
PER_TEMPLATE = 16  # per template and type (fewer when a template has fewer distinct items)

_LIST: TypeAdapter[list[ActivitySpec]] = TypeAdapter(list[ActivitySpec])


class BankError(RuntimeError):
    """A spec of the bank failed the validator."""


class ItemBank:
    """Read-only bank; iteration keeps the build order (the picker relies on it)."""

    def __init__(self, specs: Iterable[ActivitySpec]) -> None:
        self._items: dict[str, ActivitySpec] = {}
        for spec in specs:
            if spec.id in self._items:
                raise BankError(f"duplicate spec id {spec.id}")
            self._items[spec.id] = spec

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[ActivitySpec]:
        return iter(self._items.values())

    def __contains__(self, spec_id: object) -> bool:
        return spec_id in self._items

    def get(self, spec_id: str) -> ActivitySpec:
        return self._items[spec_id]

    def skills(self) -> set[str]:
        return {s for spec in self for s in spec.skill_ids}

    def for_skill(self, skill_id: str) -> list[ActivitySpec]:
        return [spec for spec in self if skill_id in spec.skill_ids]


def build_bank(
    catalog: MisconceptionCatalog,
    skills: SkillGraph,
    *,
    seed: int = 0,
    per_template: int = PER_TEMPLATE,
) -> ItemBank:
    """Generate from every template, then validate every spec (raise on the first failure)."""
    rng = random.Random(seed)
    specs: list[ActivitySpec] = []
    for template in TEMPLATES:
        mcqs, numerics = generate(template, catalog, skills, rng, per_template)
        specs += [*mcqs, *numerics]
    for more in MORE_TEMPLATES:
        specs += generate_more(more, catalog, skills, rng, per_template)
    for spec in specs:
        report = validate(spec, catalog, skills)
        if not report.ok:
            raise BankError(f"{spec.id}: {[e.code for e in report.errors]}")
    return ItemBank(specs)


def save_bank(bank: ItemBank, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _LIST.dump_python(list(bank), mode="json")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load_bank(path: Path) -> ItemBank:
    return ItemBank(_LIST.validate_json(path.read_text(encoding="utf-8")))
