"""M4: the Postgres event store keeps a session, and replaying its log gives the stored state."""

from learning_agent.config import load_settings
from learning_agent.db import connect
from learning_agent.db.migrate import migrate
from learning_agent.domain import load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.domain.skills import DEFAULT_SKILLS
from learning_agent.itembank import build_bank
from learning_agent.learner import LearnerState
from learning_agent.orchestrator import Tutor
from learning_agent.orchestrator.pg_store import PgEventStore
from learning_agent.spec.schema import MultipleChoiceSpec
from learning_agent.spec.templates import display


def test_a_session_survives_in_postgres_and_replays(database_url: str) -> None:
    with connect(database_url) as conn:
        migrate(conn)
    settings = load_settings()
    skills = load_skills(DEFAULT_SKILLS)
    catalog = load_misconceptions(DEFAULT_MISCONCEPTIONS, skills)
    bank = build_bank(catalog, skills)
    store = PgEventStore(lambda: connect(database_url))
    tutor = Tutor(bank, catalog, skills, store, settings.learner, settings.policy)
    view = tutor.start()
    sid = view.session_id
    for i in range(6):
        assert view.activity is not None
        spec = bank.get(view.activity.id)
        if isinstance(spec, MultipleChoiceSpec):
            tags = list(spec.answer_key.option_misconception)
            answer = tags[0] if i < 2 and tags else spec.answer_key.correct_id
        else:
            answer = display(spec.answer_key.value, spec.payload.expected_form)
        view = tutor.respond(sid, spec.id, answer)
    # a new tutor on the same database sees the same session (state is in the log only)
    again = Tutor(
        bank,
        catalog,
        skills,
        PgEventStore(lambda: connect(database_url)),
        settings.learner,
        settings.policy,
    )
    assert again.current(sid) == tutor.current(sid)
    events = store.events(sid)
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    stored = [e.payload["state"] for e in events if e.kind == "response_graded"][-1]
    assert again.replay(events) == LearnerState.model_validate(stored)
