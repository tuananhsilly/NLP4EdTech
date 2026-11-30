"""Learner model (M3, 05 §3.3): BKT per skill + misconception counters, rebuilt from events.

The state is a pure fold over graded answers (`replay`), so the API can recompute it from the
event log at any time (M4 criterion). Deterministic; never imports `llm`.
"""

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from learning_agent.config import LearnerSettings
from learning_agent.grading.result import GradeResult
from learning_agent.spec.schema import ActivitySpec


class SkillState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p_mastery: float
    n_evidence: int = 0
    correct_in_row: int = 0
    wrong_in_row: int = 0


class MisconceptionState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched: int = 0
    active: bool = False
    correct_since_active: int = 0
    resolved: bool = False


class LearnerState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skills: dict[str, SkillState] = {}
    misconceptions: dict[str, MisconceptionState] = {}
    last_skill: str | None = None
    answered: int = 0

    def skill(self, skill_id: str, p_init: float) -> SkillState:
        return self.skills.get(skill_id) or SkillState(p_mastery=p_init)


def bkt_update(p: float, correct: bool, *, slip: float, guess: float, learn: float) -> float:
    """Posterior P(L) after one answer, then the chance to learn (Corbett & Anderson BKT)."""
    if correct:
        post = p * (1 - slip) / (p * (1 - slip) + (1 - p) * guess)
    else:
        post = p * slip / (p * slip + (1 - p) * (1 - guess))
    return post + (1 - post) * learn


def update(
    state: LearnerState,
    spec: ActivitySpec,
    grade: GradeResult,
    settings: LearnerSettings,
    misconception_skills: dict[str, tuple[str, ...]],
) -> LearnerState:
    """A new state after one graded answer; `state` is not changed.

    A parse error or a form mismatch (right value, wrong form) is not evidence about the skill
    (M1-D6): the state only counts the answer.
    """
    new = state.model_copy(deep=True)
    new.answered += 1
    if grade.parse_error is not None or grade.form_mismatch:
        return new
    guess = settings.p_guess_choice if spec.type == "multiple_choice" else settings.p_guess_numeric
    for skill_id in spec.skill_ids:
        s = new.skill(skill_id, settings.p_init)
        s.p_mastery = bkt_update(
            s.p_mastery, grade.correct, slip=settings.p_slip, guess=guess, learn=settings.p_learn
        )
        s.n_evidence += 1
        s.correct_in_row = s.correct_in_row + 1 if grade.correct else 0
        s.wrong_in_row = 0 if grade.correct else s.wrong_in_row + 1
        new.skills[skill_id] = s
        new.last_skill = skill_id
    for mc in grade.matched_misconceptions:
        m = new.misconceptions.setdefault(mc, MisconceptionState())
        m.matched += 1
        m.correct_since_active = 0
        if m.matched >= settings.misconception_active_at:
            m.active, m.resolved = True, False
    if grade.correct:
        for mc, m in new.misconceptions.items():
            if m.active and set(misconception_skills.get(mc, ())) & set(spec.skill_ids):
                m.correct_since_active += 1
                if m.correct_since_active >= settings.misconception_resolved_after:
                    m.active, m.resolved, m.matched = False, True, 0
    return new


def replay(
    answers: Iterable[tuple[ActivitySpec, GradeResult]],
    settings: LearnerSettings,
    misconception_skills: dict[str, tuple[str, ...]],
) -> LearnerState:
    state = LearnerState()
    for spec, grade in answers:
        state = update(state, spec, grade, settings, misconception_skills)
    return state
