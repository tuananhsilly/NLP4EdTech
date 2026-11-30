import { type FormEvent, useState } from "react";

import type { RendererProps } from "./types";

export function NumericInput({ busy, onAnswer }: RendererProps<"numeric_input">) {
  const [text, setText] = useState("");
  function submit(event: FormEvent) {
    event.preventDefault();
    if (text.trim()) onAnswer(text.trim());
  }
  return (
    <form className="ask-row" onSubmit={submit}>
      <input
        aria-label="Câu trả lời"
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Ví dụ: 3/4 hoặc 1 2/3"
        autoComplete="off"
        inputMode="text"
      />
      <button type="submit" disabled={busy || !text.trim()}>
        Nộp
      </button>
    </form>
  );
}
