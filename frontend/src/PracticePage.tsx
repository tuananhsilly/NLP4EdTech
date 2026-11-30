import { type FormEvent, useEffect, useState } from "react";

import {
  ApiError,
  type FeedbackView,
  type PublicActivity,
  type SessionView,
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
      () => startSession(fetchFn),
      (v) => {
        store(v.session_id);
        setView(v);
        setFeedback(null);
        setNext(null);
      },
    );
  }

  function answer(activityId: string, text: string) {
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
          <Activity
            key={view.activity.id}
            activity={view.activity}
            busy={busy}
            onAnswer={(text) => answer(view.activity!.id, text)}
          />
        </>
      ) : (
        <div className="done">
          <Reason view={view} />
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

type ActivityProps = {
  activity: PublicActivity;
  busy: boolean;
  onAnswer: (text: string) => void;
};

function Activity({ activity, busy, onAnswer }: ActivityProps) {
  const [shownHints, setShownHints] = useState(0);
  const [text, setText] = useState("");
  const hints = activity.hints ?? [];

  function submit(event: FormEvent) {
    event.preventDefault();
    if (text.trim()) onAnswer(text.trim());
  }

  return (
    <div className="activity">
      <p className="prompt">{activity.prompt_vi}</p>
      {activity.type === "multiple_choice" ? (
        <div className="options">
          {activity.payload.options.map((o) => (
            <button key={o.id} disabled={busy} onClick={() => onAnswer(o.id)}>
              <span className="option-id">{o.id}.</span> {o.display}
            </button>
          ))}
        </div>
      ) : (
        <form className="ask-row" onSubmit={submit}>
          <input
            aria-label="Câu trả lời"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Ví dụ: 3/4 hoặc 1 2/3"
            autoComplete="off"
          />
          <button type="submit" disabled={busy || !text.trim()}>
            Nộp
          </button>
        </form>
      )}
      {hints.slice(0, shownHints).map((h) => (
        <p key={h.level} className="hint">
          Gợi ý {h.level}: {h.text_vi}
        </p>
      ))}
      {shownHints < hints.length && (
        <button className="link" onClick={() => setShownHints(shownHints + 1)}>
          Xem gợi ý {shownHints + 1}
        </button>
      )}
    </div>
  );
}
