"""M4 core: a full session through the tutor, replay of the event log, no answer key leaked."""

import json

import pytest

from learning_agent.config import load_settings
from learning_agent.domain import load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.domain.skills import DEFAULT_SKILLS
from learning_agent.grading import Answer
from learning_agent.grading.reference import reference_answer
from learning_agent.itembank import ItemBank, build_bank
from learning_agent.learner import LearnerState
from learning_agent.orchestrator import (
    ActivityClosed,
    MemoryEventStore,
    SessionNotFound,
    SessionView,
    Tutor,
    UnknownSkill,
)
from learning_agent.spec.schema import MultipleChoiceSpec

SETTINGS = load_settings()
SKILLS = load_skills(DEFAULT_SKILLS)
CATALOG = load_misconceptions(DEFAULT_MISCONCEPTIONS, SKILLS)
BANK = build_bank(CATALOG, SKILLS)


def _tutor() -> Tutor:
    return Tutor(BANK, CATALOG, SKILLS, MemoryEventStore(), SETTINGS.learner, SETTINGS.policy)


def right_answer(bank: ItemBank, activity_id: str) -> Answer:
    return reference_answer(bank.get(activity_id))


def misconception_answer(bank: ItemBank, activity_id: str, mc: str | None = None) -> str | None:
    """An option that carries `mc` (any misconception when None)."""
    spec = bank.get(activity_id)
    if isinstance(spec, MultipleChoiceSpec):
        tags = spec.answer_key.option_misconception
        return next((o for o, m in tags.items() if mc in (None, m)), None)
    return None


def assert_no_answer_key(view: SessionView) -> None:
    text = json.dumps(view.model_dump(mode="json"))
    assert "answer_key" not in text and "option_misconception" not in text


def test_a_student_who_is_always_right_masters_every_skill() -> None:
    tutor = _tutor()
    view = tutor.start()
    steps = 0
    while view.activity is not None:
        assert_no_answer_key(view)
        view = tutor.respond(
            view.session_id, view.activity.id, right_answer(BANK, view.activity.id)
        )
        assert view.feedback is not None and view.feedback.correct
        steps += 1
        assert steps < 120
    assert view.decision.branch == "done"
    assert all(p.mastered for p in view.progress)


def test_a_repeated_misconception_is_remediated_then_resolved() -> None:
    tutor = _tutor()
    view = tutor.start("frac.add_sub.like_den")
    sid = view.session_id
    for _ in range(2):
        assert view.activity is not None
        # like-denominator add and sub both carry this one (the first activities are MCQs)
        wrong = misconception_answer(BANK, view.activity.id, "MC_ADD_SUB_NUM_MUL_DEN")
        assert wrong is not None
        view = tutor.respond(sid, view.activity.id, wrong)
        assert view.feedback is not None and view.feedback.misconceptions
    assert view.decision.branch == "remediate"
    assert any(m.active for m in view.misconceptions)
    for _ in range(2):
        assert view.activity is not None
        view = tutor.respond(sid, view.activity.id, right_answer(BANK, view.activity.id))
    assert not any(m.active for m in view.misconceptions)
    assert any(m.resolved for m in view.misconceptions)


def test_replaying_the_log_gives_the_stored_state() -> None:
    tutor = _tutor()
    view = tutor.start()
    sid = view.session_id
    for i in range(8):
        assert view.activity is not None
        aid = view.activity.id
        answer = (misconception_answer(BANK, aid) if i % 3 == 0 else None) or right_answer(
            BANK, aid
        )
        view = tutor.respond(sid, aid, answer)
    events = tutor.store.events(sid)
    stored = [e.payload["state"] for e in events if e.kind == "response_graded"][-1]
    assert tutor.replay(events) == LearnerState.model_validate(stored)


def test_an_unreadable_answer_keeps_the_same_activity() -> None:
    tutor = _tutor()
    view = tutor.start()
    assert view.activity is not None
    first = view.activity.id
    view = tutor.respond(view.session_id, first, "Z")
    assert view.feedback is not None and view.feedback.retry
    assert view.feedback.solution is None  # not revealed while the activity is open
    assert view.activity is not None and view.activity.id == first
    assert tutor.current(view.session_id).activity == view.activity


def test_answers_to_another_activity_or_session_are_refused() -> None:
    tutor = _tutor()
    view = tutor.start()
    with pytest.raises(ActivityClosed):
        tutor.respond(view.session_id, "t.mul.mc.000", "A")
    with pytest.raises(SessionNotFound):
        tutor.respond("no-such-session", "x", "A")


def test_a_session_can_start_from_one_skill_and_its_dependents() -> None:
    tutor = _tutor()
    view = tutor.start("frac.compare")
    assert [p.skill_id for p in view.progress] == ["frac.compare"]
    assert view.activity is not None and view.activity.type == "ordering"
    with pytest.raises(UnknownSkill):
        tutor.start("frac.simplify")  # no activities


def test_the_path_starts_with_manipulatives_for_the_concept() -> None:
    view = _tutor().start()
    assert view.progress[0].skill_id == "frac.concept"
    assert view.activity is not None
    assert view.activity.type in ("fraction_model", "number_line")
