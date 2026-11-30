"""M3: BKT update, misconception counter, and one test per policy branch (05 §3.4)."""

from learning_agent.config import load_settings
from learning_agent.domain import load_misconceptions, load_skills
from learning_agent.domain.misconceptions import DEFAULT_MISCONCEPTIONS
from learning_agent.domain.skills import DEFAULT_SKILLS
from learning_agent.learner import LearnerState, MisconceptionState, SkillState, bkt_update
from learning_agent.policy import DIAGNOSE_TYPES, PRACTICE_TYPES, decide

SETTINGS = load_settings()
L, P = SETTINGS.learner, SETTINGS.policy
SKILLS = load_skills(DEFAULT_SKILLS)
CATALOG = load_misconceptions(DEFAULT_MISCONCEPTIONS, SKILLS)
PATH = [
    "frac.add_sub.like_den",
    "frac.add_sub.unlike_den",
    "frac.mul",
    "frac.div",
    "frac.mixed.ops",
]


def _decide(state: LearnerState):  # noqa: ANN202
    return decide(state, PATH, SKILLS, CATALOG, L, P)


def _mastered() -> SkillState:
    return SkillState(p_mastery=0.99, n_evidence=5)


def test_bkt_moves_towards_the_evidence() -> None:
    up = bkt_update(0.3, True, slip=0.1, guess=0.25, learn=0.15)
    down = bkt_update(0.3, False, slip=0.1, guess=0.25, learn=0.15)
    assert down < 0.3 < up < 1


def test_an_empty_state_diagnoses_the_first_skill() -> None:
    d = _decide(LearnerState())
    assert (d.branch, d.skill_id, d.activity_types) == ("diagnose", PATH[0], DIAGNOSE_TYPES)


def test_an_active_misconception_comes_first() -> None:
    state = LearnerState(
        skills={PATH[0]: _mastered()},
        misconceptions={"MC_MUL_KEEP_COMMON_DEN": MisconceptionState(matched=2, active=True)},
    )
    d = _decide(state)
    assert (d.branch, d.skill_id, d.misconception_id) == (
        "remediate",
        "frac.mul",
        "MC_MUL_KEEP_COMMON_DEN",
    )
    assert "Em hay nhầm" in d.reason_vi


def test_three_errors_in_a_row_review_the_weakest_prerequisite_once() -> None:
    state = LearnerState(skills={s: _mastered() for s in PATH[:4]}, last_skill="frac.mixed.ops")
    state.skills["frac.div"] = SkillState(p_mastery=0.96, n_evidence=3)  # weakest prerequisite
    state.skills["frac.mixed.ops"] = SkillState(p_mastery=0.1, n_evidence=4, wrong_in_row=3)
    d = _decide(state)
    assert (d.branch, d.skill_id, d.activity_types) == ("review", "frac.div", PRACTICE_TYPES)
    # after the review activity the student goes back to the current skill
    state.last_skill = "frac.div"
    assert _decide(state).skill_id == "frac.mixed.ops"


def test_errors_without_a_prerequisite_on_the_path_keep_practising() -> None:
    state = LearnerState(
        skills={PATH[0]: SkillState(p_mastery=0.2, n_evidence=5, wrong_in_row=3)},
        last_skill=PATH[0],
    )
    assert _decide(state).branch == "practice"


def test_practice_after_enough_evidence_below_threshold() -> None:
    state = LearnerState(skills={PATH[0]: SkillState(p_mastery=0.6, n_evidence=3)})
    d = _decide(state)
    assert (d.branch, d.activity_types) == ("practice", PRACTICE_TYPES)


def test_advance_when_the_last_skill_is_mastered() -> None:
    state = LearnerState(skills={PATH[0]: _mastered()}, last_skill=PATH[0])
    d = _decide(state)
    assert (d.branch, d.skill_id) == ("advance", PATH[1])


def test_done_when_every_skill_is_mastered() -> None:
    d = _decide(LearnerState(skills={s: _mastered() for s in PATH}))
    assert (d.branch, d.skill_id) == ("done", None)
