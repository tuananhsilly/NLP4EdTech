"""The learning loop: present an activity, grade the answer, update the learner, decide again."""

from typing import Any

from pydantic import BaseModel, ConfigDict

from learning_agent.config import LearnerSettings, PolicySettings
from learning_agent.domain import MisconceptionCatalog, SkillGraph
from learning_agent.grading import Answer, GradeResult, grade
from learning_agent.itembank import ItemBank
from learning_agent.learner import LearnerState, update
from learning_agent.orchestrator.events import Event, EventKind, EventStore
from learning_agent.policy import Branch, Decision, decide, mastered, pick
from learning_agent.spec.schema import (
    ActivitySpec,
    FractionModelSpec,
    MultipleChoiceSpec,
    NumberLineSpec,
    NumericInputSpec,
    PublicActivitySpec,
    StepByStepSpec,
)
from learning_agent.spec.templates import display

FORM_VI = {"fraction": "phân số tối giản", "mixed": "hỗn số", "integer": "số tự nhiên"}
PARSE_ERROR_VI = "Mình chưa đọc được câu trả lời. Em viết lại theo dạng 3/4 hoặc 1 2/3 nhé."


class ActivityClosed(ValueError):
    """The answer is not for the activity the session is waiting on."""


class UnknownSkill(ValueError):
    """The starting skill has no activities."""


class _Out(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DecisionView(_Out):
    branch: Branch
    skill_id: str | None
    skill_name_vi: str | None
    reason_vi: str


class SkillInfo(_Out):
    skill_id: str
    name_vi: str


class SkillProgress(_Out):
    skill_id: str
    name_vi: str
    p_mastery: float
    n_evidence: int
    mastered: bool


class MisconceptionView(_Out):
    id: str
    description_vi: str
    remediation_vi: str
    matched: int
    active: bool
    resolved: bool


class FeedbackView(_Out):
    correct: bool
    message_vi: str
    retry: bool  # parse error: answer the same activity again
    form_mismatch: bool
    normalized_answer: str | None
    misconceptions: list[MisconceptionView]
    solution: str | None  # the right answer, only once the activity is closed


class SessionView(_Out):
    session_id: str
    activity: PublicActivitySpec | None
    decision: DecisionView
    feedback: FeedbackView | None = None
    progress: list[SkillProgress]
    misconceptions: list[MisconceptionView]
    answered: int


class Tutor:
    def __init__(
        self,
        bank: ItemBank,
        catalog: MisconceptionCatalog,
        skills: SkillGraph,
        store: EventStore,
        learner: LearnerSettings,
        policy: PolicySettings,
    ) -> None:
        self.bank, self.catalog, self.skills, self.store = bank, catalog, skills, store
        self.learner, self.policy = learner, policy
        has_items = bank.skills()
        self.path = [s for s in skills.topo_order() if s in has_items]
        self._mc_skills = {m.id: m.skill_ids for m in catalog}

    # --- public API ----------------------------------------------------------------------

    def curriculum(self) -> list[SkillInfo]:
        """The skills that have activities, in learning order (to pick a starting skill)."""
        return [SkillInfo(skill_id=s, name_vi=self.skills.get(s).name_vi) for s in self.path]

    def start(self, skill_id: str | None = None) -> SessionView:
        """A new session over the whole path, or from `skill_id` and the skills built on it."""
        if skill_id is not None and skill_id not in self.path:
            raise UnknownSkill(skill_id)
        session_id = self.store.create_session()
        state = LearnerState()
        path = self._path_from(skill_id)
        decision, spec = self._next(state, set(), path)
        self.store.append(
            session_id,
            [("session_started", {"skill_id": skill_id}), self._presented(decision, spec)],
        )
        return self._view(session_id, state, decision, spec, path=path)

    def respond(self, session_id: str, activity_id: str, answer: Answer) -> SessionView:
        events = self.store.events(session_id)
        path = self._path_of(events)
        state = self.replay(events)
        open_id = _open_activity(events)
        if open_id is None or open_id != activity_id:
            raise ActivityClosed(f"the session waits on {open_id}, not {activity_id}")
        spec = self.bank.get(activity_id)
        result = grade(spec, answer, self.catalog)
        if result.parse_error is not None:
            self.store.append(session_id, [_graded(spec.id, answer, result, None)])
            decision = _decision_of(events)
            feedback = self._feedback(spec, result, closed=False)
            return self._view(session_id, state, decision, spec, feedback, path=path)
        state = update(state, spec, result, self.learner, self._mc_skills)
        decision, next_spec = self._next(state, _presented_ids(events), path)
        new: list[tuple[EventKind, dict[str, Any]]] = [_graded(spec.id, answer, result, state)]
        if next_spec is not None:
            new.append(self._presented(decision, next_spec))
        self.store.append(session_id, new)
        feedback = self._feedback(spec, result, closed=True)
        return self._view(session_id, state, decision, next_spec, feedback, path=path)

    def current(self, session_id: str) -> SessionView:
        events = self.store.events(session_id)
        path = self._path_of(events)
        state = self.replay(events)
        open_id = _open_activity(events)
        if open_id is None:  # finished: decide again rather than show the last reason
            decision = self._next(state, set(), path)[0]
            return self._view(session_id, state, decision, None, path=path)
        spec = self.bank.get(open_id)
        return self._view(session_id, state, _decision_of(events), spec, path=path)

    def replay(self, events: list[Event]) -> LearnerState:
        """The learner state rebuilt from the graded answers of the log."""
        state = LearnerState()
        for e in events:
            if e.kind == "response_graded":
                spec = self.bank.get(e.payload["activity_id"])
                result = GradeResult.model_validate(e.payload["grade"])
                state = update(state, spec, result, self.learner, self._mc_skills)
        return state

    # --- internals -----------------------------------------------------------------------

    def _path_from(self, skill_id: str | None) -> list[str]:
        if skill_id is None:
            return self.path
        return [s for s in self.path if s == skill_id or skill_id in self._ancestors(s)]

    def _ancestors(self, skill_id: str) -> set[str]:
        out: set[str] = set()
        todo = list(self.skills.prerequisites(skill_id))
        while todo:
            p = todo.pop()
            if p not in out:
                out.add(p)
                todo.extend(self.skills.prerequisites(p))
        return out

    def _path_of(self, events: list[Event]) -> list[str]:
        started = next((e for e in events if e.kind == "session_started"), None)
        return self._path_from(started.payload["skill_id"] if started else None)

    def _next(
        self, state: LearnerState, seen: set[str], path: list[str]
    ) -> tuple[Decision, ActivitySpec | None]:
        decision = decide(state, path, self.skills, self.catalog, self.learner, self.policy)
        if decision.skill_id is None:
            return decision, None
        return decision, pick(decision, self.bank.for_skill(decision.skill_id), seen, self.catalog)

    def _presented(
        self, decision: Decision, spec: ActivitySpec | None
    ) -> tuple[EventKind, dict[str, Any]]:
        return (
            "activity_presented",
            {
                "activity_id": spec.id if spec else None,
                "decision": decision.model_dump(mode="json"),
            },
        )

    def _feedback(self, spec: ActivitySpec, result: GradeResult, *, closed: bool) -> FeedbackView:
        mcs = [self._mc_view(m, None) for m in result.matched_misconceptions]
        if result.parse_error is not None:
            message = PARSE_ERROR_VI
        elif result.correct:
            message = "Đúng rồi!"
        elif result.form_mismatch:
            form = _expected_form(spec, result)
            message = (
                f"Giá trị đúng, nhưng em cần viết kết quả dưới dạng {FORM_VI.get(form, form)}."
            )
        elif mcs:
            message = mcs[0].remediation_vi
        else:
            message = spec.feedback.default or "Chưa đúng."
        if result.step_index_failed is not None and not result.correct:
            message = f"Em sai ở bước {result.step_index_failed + 1}. {message}"
        return FeedbackView(
            correct=result.correct,
            message_vi=message,
            retry=not closed,
            form_mismatch=result.form_mismatch,
            normalized_answer=result.normalized_answer,
            misconceptions=mcs,
            solution=_solution(spec) if closed else None,
        )

    def _mc_view(self, mc_id: str, state: LearnerState | None) -> MisconceptionView:
        m = self.catalog.get(mc_id)
        s = state.misconceptions.get(mc_id) if state else None
        return MisconceptionView(
            id=mc_id,
            description_vi=m.description_vi,
            remediation_vi=m.remediation_vi,
            matched=s.matched if s else 0,
            active=s.active if s else False,
            resolved=s.resolved if s else False,
        )

    def _view(
        self,
        session_id: str,
        state: LearnerState,
        decision: Decision,
        spec: ActivitySpec | None,
        feedback: FeedbackView | None = None,
        *,
        path: list[str],
    ) -> SessionView:
        progress = [
            SkillProgress(
                skill_id=s,
                name_vi=self.skills.get(s).name_vi,
                p_mastery=round(state.skill(s, self.learner.p_init).p_mastery, 3),
                n_evidence=state.skill(s, self.learner.p_init).n_evidence,
                mastered=mastered(state, s, self.learner, self.policy),
            )
            for s in path
        ]
        return SessionView(
            session_id=session_id,
            activity=spec.to_public() if spec else None,
            decision=DecisionView(
                branch=decision.branch,
                skill_id=decision.skill_id,
                skill_name_vi=self.skills.get(decision.skill_id).name_vi
                if decision.skill_id
                else None,
                reason_vi=decision.reason_vi,
            ),
            feedback=feedback,
            progress=progress,
            misconceptions=[self._mc_view(m, state) for m in state.misconceptions],
            answered=state.answered,
        )


def _graded(
    activity_id: str, raw: Answer, result: GradeResult, state: LearnerState | None
) -> tuple[EventKind, dict[str, Any]]:
    payload: dict[str, Any] = {
        "activity_id": activity_id,
        "raw": raw,
        "grade": result.model_dump(mode="json"),
        "closes": state is not None,
    }
    if state is not None:
        payload["state"] = state.model_dump(mode="json")
    return ("response_graded", payload)


def _open_activity(events: list[Event]) -> str | None:
    """The activity presented last, unless an answer closed it since."""
    for e in reversed(events):
        if e.kind == "response_graded" and e.payload["closes"]:
            return None
        if e.kind == "activity_presented":
            return e.payload["activity_id"]
    return None


def _decision_of(events: list[Event]) -> Decision:
    last = next(e for e in reversed(events) if e.kind == "activity_presented")
    return Decision.model_validate(last.payload["decision"])


def _presented_ids(events: list[Event]) -> set[str]:
    return {
        e.payload["activity_id"]
        for e in events
        if e.kind == "activity_presented" and e.payload["activity_id"]
    }


def _expected_form(spec: ActivitySpec, result: GradeResult) -> str:
    if isinstance(spec, NumericInputSpec):
        return spec.payload.expected_form
    if isinstance(spec, StepByStepSpec) and result.step_index_failed is not None:
        return spec.payload.steps[result.step_index_failed].expected_form
    return "fraction"


def _solution(spec: ActivitySpec) -> str:
    """The right answer in words, shown once the activity is closed."""
    if isinstance(spec, MultipleChoiceSpec):
        option = next(o for o in spec.payload.options if o.id == spec.answer_key.correct_id)
        return f"{option.id}. {option.display}"
    if isinstance(spec, NumericInputSpec):
        return display(spec.answer_key.value, spec.payload.expected_form)
    if isinstance(spec, StepByStepSpec):
        return " → ".join(
            display(v, s.expected_form)
            for v, s in zip(spec.answer_key.steps, spec.payload.steps, strict=True)
        )
    if isinstance(spec, NumberLineSpec):
        value = spec.answer_key.value
        return f"điểm {display(value, 'mixed')}"
    if isinstance(spec, FractionModelSpec):
        shaded = spec.answer_key.value * spec.payload.parts
        return f"tô {shaded} trên {spec.payload.parts} phần"
    displays = {i.id: i.display for i in spec.payload.items}
    sign = " < " if spec.payload.direction == "asc" else " > "
    return sign.join(displays[i] for i in spec.answer_key.order)
