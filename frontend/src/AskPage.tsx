import { useState } from "react";

import { ApiError, type AskResponse, ask } from "./api/client";
import { AnswerView } from "./components/AnswerView";
import { AskForm } from "./components/AskForm";

type State =
  | { phase: "idle" }
  | { phase: "loading" }
  | { phase: "done"; result: AskResponse }
  | { phase: "error"; message: string };

export function AskPage() {
  const [state, setState] = useState<State>({ phase: "idle" });

  async function onAsk(question: string) {
    setState({ phase: "loading" });
    try {
      setState({ phase: "done", result: await ask(question) });
    } catch (error) {
      const message =
        error instanceof ApiError ? error.message : "Có lỗi xảy ra. Em thử lại sau nhé.";
      setState({ phase: "error", message });
    }
  }

  return (
    <section>
      <h2 className="page-title">Hỏi đáp về phân số</h2>
      <AskForm busy={state.phase === "loading"} onAsk={(q) => void onAsk(q)} />
      {state.phase === "error" && (
        <p className="error" role="alert">
          {state.message}
        </p>
      )}
      {/* Unmounted while loading, so a new answer starts with no source opened */}
      {state.phase === "done" && <AnswerView result={state.result} />}
      <footer>
        Câu trả lời do AI viết dựa trên các đoạn sách được trích dẫn và có thể sai. Em hãy bấm vào
        số trong ngoặc [ ] để đọc đoạn sách gốc.
      </footer>
    </section>
  );
}
