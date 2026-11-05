import { type FormEvent, useState } from "react";

type Props = {
  busy: boolean;
  onAsk: (question: string) => void;
};

export function AskForm({ busy, onAsk }: Props) {
  const [question, setQuestion] = useState("");
  const empty = question.trim() === "";

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!busy && !empty) {
      onAsk(question.trim());
    }
  }

  return (
    <form className="ask-form" onSubmit={submit}>
      <label htmlFor="question">Câu hỏi của em</label>
      <div className="ask-row">
        <input
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ví dụ: Muốn nhân hai phân số ta làm thế nào?"
          autoComplete="off"
        />
        <button type="submit" disabled={busy || empty}>
          {busy ? "Đang trả lời…" : "Hỏi"}
        </button>
      </div>
    </form>
  );
}
