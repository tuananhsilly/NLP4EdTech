"""Rule-based policy (M3, 05 §3.4): learner state -> next activity request, with a reason.

Priority: 1 remediate an active misconception · 2 review a weak prerequisite after repeated
errors · 3 diagnose (multiple choice) while evidence is thin · 4 practice (typed answer) below
the mastery threshold · 5 advance to the next skill of the graph. `decide` is a pure function,
so each branch has a unit test and a simulator can evaluate it later (06 M3).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from learning_agent.config import LearnerSettings, PolicySettings
from learning_agent.domain import MisconceptionCatalog, SkillGraph
from learning_agent.learner import LearnerState
from learning_agent.mathx.problem import Problem
from learning_agent.spec.schema import (
    ActivitySpec,
    ActivityType,
    MultipleChoiceSpec,
    NumericInputSpec,
    StepByStepSpec,
)

type Branch = Literal["remediate", "review", "diagnose", "practice", "advance", "done"]
# Which activity types serve each kind of decision (05 §3.4 "chọn loại hoạt động"): diagnosis
# by multiple choice or a manipulative, practice by typed answers, steps or a manipulative.
DIAGNOSE_TYPES: frozenset[ActivityType] = frozenset(
    {"multiple_choice", "fraction_model", "number_line", "ordering"}
)
PRACTICE_TYPES: frozenset[ActivityType] = frozenset(
    {"numeric_input", "step_by_step", "fraction_model", "number_line", "ordering"}
)
REMEDIATE_TYPES: frozenset[ActivityType] = frozenset({"multiple_choice", "step_by_step"})


class Decision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    branch: Branch
    skill_id: str | None  # None only when branch == "done"
    activity_types: frozenset[ActivityType]  # empty only when branch == "done"
    misconception_id: str | None = None
    reason_vi: str


def mastered(
    state: LearnerState, skill_id: str, learner: LearnerSettings, policy: PolicySettings
) -> bool:
    s = state.skill(skill_id, learner.p_init)
    return s.p_mastery >= policy.mastery_threshold and s.n_evidence >= policy.min_evidence


def current_skill(
    state: LearnerState, path: list[str], learner: LearnerSettings, policy: PolicySettings
) -> str | None:
    """First skill of the learning path (topological order) not yet mastered."""
    return next((s for s in path if not mastered(state, s, learner, policy)), None)


def decide(
    state: LearnerState,
    path: list[str],
    skills: SkillGraph,
    catalog: MisconceptionCatalog,
    learner: LearnerSettings,
    policy: PolicySettings,
) -> Decision:
    """`path`: the skills that have activities, in topological order."""
    # 1. an active misconception on a skill of the path
    for mc_id, m in state.misconceptions.items():
        if not m.active:
            continue
        mc = catalog.get(mc_id)
        skill = next((s for s in mc.skill_ids if s in path), None)
        if skill is not None:
            return Decision(
                branch="remediate",
                skill_id=skill,
                activity_types=REMEDIATE_TYPES,
                misconception_id=mc_id,
                reason_vi=(
                    f"Em hay nhầm: {mc.description_vi.rstrip('.')}. Mình luyện riêng phần này nhé."
                ),
            )
    current = current_skill(state, path, learner, policy)
    if current is None:
        return Decision(
            branch="done",
            skill_id=None,
            activity_types=frozenset(),
            reason_vi="Em đã nắm hết các kỹ năng của buổi học này. Giỏi lắm!",
        )
    name = skills.get(current).name_vi
    s = state.skill(current, learner.p_init)
    # 2. repeated errors on the current skill: one activity on its weakest prerequisite, then back.
    # Prerequisites on the path are already mastered (the path is topological), so 05 §3.4's
    # "prerequisite P(L) < 0.6" cannot hold here; the weakest one is reviewed instead.
    if s.wrong_in_row >= policy.review_after_wrong and state.last_skill == current:
        prereqs = [p for p in _ancestors(skills, current) if p in path]
        if prereqs:
            weakest = min(prereqs, key=lambda p: state.skill(p, learner.p_init).p_mastery)
            return Decision(
                branch="review",
                skill_id=weakest,
                activity_types=PRACTICE_TYPES,
                reason_vi=(
                    f"Em sai mấy câu liền. Ôn lại phần “{skills.get(weakest).name_vi}” trước đã."
                ),
            )
    # 5. advance: the skill just practised is mastered and the path moved on
    last = state.last_skill
    if (
        last is not None
        and last != current
        and last in path
        and mastered(state, last, learner, policy)
    ):
        return Decision(
            branch="advance",
            skill_id=current,
            activity_types=DIAGNOSE_TYPES,
            reason_vi=f"Em đã nắm phần “{skills.get(last).name_vi}” rồi! Chuyển sang “{name}”.",
        )
    # 3. thin evidence
    if s.n_evidence < policy.min_evidence:
        return Decision(
            branch="diagnose",
            skill_id=current,
            activity_types=DIAGNOSE_TYPES,
            reason_vi=f"Làm thử vài câu “{name}” để mình biết em đang ở đâu.",
        )
    # 4. practice
    return Decision(
        branch="practice",
        skill_id=current,
        activity_types=PRACTICE_TYPES,
        reason_vi=f"Luyện thêm “{name}”.",
    )


def _ancestors(skills: SkillGraph, skill_id: str) -> list[str]:
    """All prerequisites (direct first), each once."""
    out: list[str] = []
    todo = list(skills.prerequisites(skill_id))
    while todo:
        p = todo.pop(0)
        if p not in out:
            out.append(p)
            todo.extend(skills.prerequisites(p))
    return out


def targets(spec: ActivitySpec, misconception_id: str, catalog: MisconceptionCatalog) -> bool:
    """Can a wrong answer to `spec` reveal `misconception_id`?"""
    if isinstance(spec, MultipleChoiceSpec):
        return misconception_id in spec.answer_key.option_misconception.values()
    if not isinstance(spec, NumericInputSpec | StepByStepSpec):
        return False
    rule = catalog.rule_of(misconception_id)
    return _diagnostic(rule.apply(spec.problem), rule.coincides(spec.problem), spec.problem)


def _diagnostic(value: object, coincides: bool, problem: Problem) -> bool:
    return value is not None and not coincides and value != problem.value()


def pick(
    decision: Decision,
    items: list[ActivitySpec],
    seen: set[str],
    catalog: MisconceptionCatalog,
) -> ActivitySpec | None:
    """First unseen item of the skill, preferring the requested type and the targeted
    misconception; falls back to any type, then to seen items (bank order is random)."""
    pool = [i for i in items if decision.skill_id in i.skill_ids]
    mc = decision.misconception_id

    # rotate the templates of a skill (e.g. add, then sub) instead of draining the first one
    used: dict[str | None, int] = {}
    for i in pool:
        if i.id in seen:
            used[i.provenance.template_id] = used.get(i.provenance.template_id, 0) + 1

    def rank(item: ActivitySpec) -> tuple[bool, bool, bool, int]:
        return (
            item.id in seen,
            mc is not None and not targets(item, mc, catalog),
            item.type not in decision.activity_types,
            used.get(item.provenance.template_id, 0),
        )

    return min(pool, key=rank, default=None)
