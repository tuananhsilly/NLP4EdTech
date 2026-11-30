import { useEffect, useState } from "react";

import { ActivityView } from "./activities/ActivityView";
import {
  ApiError,
  type CurriculumSkill,
  type FeedbackView,
  type SessionView,
  getCurriculum,
  getSession,
  startSession,
  submitResponse,
} from "./api/client";

const STORAGE_KEY = "practice-session-id";

const BRANCH_VI: Record<SessionView["decision"]["branch"], string> = {
  remediate: "Sửa lỗi sai",
  review: "Ôn tập",
  diagnose: "Chẩn đoán",
  practice: "Luyện tập",
  advance: "Lên bài mới",
  done: "Hoàn thành",
};

function readStored(): string | null {
  try {
    return localStorage.getItem(STORAGE_KEY);
  } catch {
    return null;
  }
}

function store(id: string | null) {
  try {
    if (id) localStorage.setItem(STORAGE_KEY, id);
    else localStorage.removeItem(STORAGE_KEY);
  } catch {
    // private mode: the session is simply not resumed
  }
}

type Props = { fetchFn?: typeof fetch };

export function PracticePage({ fetchFn = fetch }: Props) {
  // `view` is what the page shows; `next` holds the server's next step while feedback is read
  const [view, setView] = useState<SessionView | null>(null);
  const [feedback, setFeedback] = useState<FeedbackView | null>(null);
  const [next, setNext] = useState<SessionView | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [skills, setSkills] = useState<CurriculumSkill[]>([]);
  const [startSkill, setStartSkill] = useState("");

  useEffect(() => {
    void getCurriculum(fetchFn).then(setSkills);
  }, [fetchFn]);

  useEffect(() => {
    const id = readStored();
    if (id) {
      getSession(id, fetchFn).then(setView, () => store(null));
    }
  }, [fetchFn]);

  async function run(call: () => Promise<SessionView>, onDone: (v: SessionView) => void) {
    setBusy(true);
    setError(null);
    try {
      onDone(await call());
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Có lỗi xảy ra. Em thử lại sau nhé.");
    } finally {
      setBusy(false);
    }
  }

  function start() {
    void run(
      () => startSession(startSkill || null, fetchFn),
      (v) => {
        store(v.session_id);
        setView(v);
        setFeedback(null);
        setNext(null);
      },
    );
  }

  function answer(activityId: string, text: string | string[]) {
    if (!view) return;
    void run(
      () => submitResponse(view.session_id, activityId, text, fetchFn),
      (v) => {
        setFeedback(v.feedback ?? null);
        if (v.feedback?.retry) {
          setView(v); // same activity, answer again
        } else {
          setNext(v);
        }
      },
    );
  }

  function proceed() {
    if (next) setView(next);
    setNext(null);
    setFeedback(null);
  }

  if (!view) {
    return (
      <section className="practice">
        <p>
          Mỗi bài hệ thống chọn theo những gì em đã làm. Khi em sai theo một kiểu quen thuộc, hệ
          thống sẽ chỉ ra và cho em luyện riêng phần đó.
        </p>
        <StartSkill skills={skills} value={startSkill} onChange={setStartSkill} />
        <button className="primary" onClick={start} disabled={busy}>
          {busy ? "Đang tạo buổi học…" : "Bắt đầu học"}
        </button>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
      </section>
    );
  }

  const shown = next ?? view;
  return (
    <section className="practice">
      <Progress view={shown} />
      {feedback && <Feedback feedback={feedback} />}
      {next ? (
        <button className="primary" onClick={proceed}>
          {next.activity ? "Bài tiếp theo" : "Xem kết quả"}
        </button>
      ) : view.activity ? (
        <>
          <Reason view={view} />
          <ActivityView
            key={view.activity.id}
            activity={view.activity}
            busy={busy}
            onAnswer={(text) => answer(view.activity!.id, text)}
          />
        </>
      ) : (
        <div className="done">
          <Reason view={view} />
          <StartSkill skills={skills} value={startSkill} onChange={setStartSkill} />
          <button className="primary" onClick={start} disabled={busy}>
            Bắt đầu buổi mới
          </button>
        </div>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}

function Reason({ view }: { view: SessionView }) {
  return (
    <aside className="reason" aria-label="Vì sao bài này?">
      <span className="badge">{BRANCH_VI[view.decision.branch]}</span>
      <strong>Vì sao bài này?</strong> {view.decision.reason_vi}
    </aside>
  );
}

function Progress({ view }: { view: SessionView }) {
  const active = view.misconceptions.filter((m) => m.active);
  return (
    <div className="progress">
      <ul>
        {view.progress.map((p) => (
          <li key={p.skill_id} className={p.mastered ? "mastered" : undefined}>
            <span>{p.name_vi}</span>
            <meter min={0} max={1} value={p.p_mastery} aria-label={`Mức thạo: ${p.name_vi}`} />
            <span className="pct">{p.mastered ? "✓" : `${Math.round(p.p_mastery * 100)}%`}</span>
          </li>
        ))}
      </ul>
      {active.length > 0 && (
        <p className="watch">Đang chú ý lỗi: {active.map((m) => m.description_vi).join("; ")}</p>
      )}
      <p className="muted">Đã làm {view.answered} bài.</p>
    </div>
  );
}

function Feedback({ feedback }: { feedback: FeedbackView }) {
  const kind = feedback.correct ? "correct" : feedback.retry ? "retry" : "wrong";
  return (
    <div className={`feedback ${kind}`} role="status">
      <p>
        <strong>{feedback.correct ? "Đúng rồi!" : feedback.retry ? "Viết lại nhé" : "Chưa đúng"}</strong>
        {!feedback.correct && <> {feedback.message_vi}</>}
      </p>
      {feedback.misconceptions.length > 0 && (
        <p className="muted">
          Có thể em đã: {feedback.misconceptions.map((m) => m.description_vi).join("; ")}
        </p>
      )}
      {!feedback.correct && feedback.solution && <p>Đáp án đúng: {feedback.solution}</p>}
    </div>
  );
}

type StartSkillProps = {
  skills: CurriculumSkill[];
  value: string;
  onChange: (skillId: string) => void;
};

/** Start from the beginning, or from one skill and the skills built on it (handy for demos). */
function StartSkill({ skills, value, onChange }: StartSkillProps) {
  if (skills.length === 0) return null;
  return (
    <p className="start-skill">
      <label htmlFor="start-skill">Bắt đầu từ: </label>
      <select id="start-skill" value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">Từ đầu (khái niệm phân số)</option>
        {skills.map((s) => (
          <option key={s.skill_id} value={s.skill_id}>
            {s.name_vi}
          </option>
        ))}
      </select>
    </p>
  );
}
