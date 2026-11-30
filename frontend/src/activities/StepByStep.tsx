import { type FormEvent, useState } from "react";

import type { RendererProps } from "./types";

/** One input per step; the server grades the steps in order and names the first wrong one. */
export function StepByStep({ activity, busy, onAnswer }: RendererProps<"step_by_step">) {
  const steps = activity.payload.steps;
  const [values, setValues] = useState<string[]>(() => steps.map(() => ""));
  const complete = values.every((v) => v.trim() !== "");

  function submit(event: FormEvent) {
    event.preventDefault();
    if (complete) onAnswer(values.map((v) => v.trim()));
  }

  return (
    <form className="steps" onSubmit={submit}>
      <ol>
        {steps.map((step, i) => (
          <li key={i}>
            <label htmlFor={`step-${i}`}>{step.prompt_vi}</label>
            <input
              id={`step-${i}`}
              value={values[i]}
              onChange={(e) => setValues((vs) => vs.map((v, j) => (j === i ? e.target.value : v)))}
              autoComplete="off"
              // the next step only makes sense once this one has an answer
              disabled={i > 0 && (values[i - 1] ?? "").trim() === ""}
            />
          </li>
        ))}
      </ol>
      <button className="primary" type="submit" disabled={busy || !complete}>
        Nộp
      </button>
    </form>
  );
}
