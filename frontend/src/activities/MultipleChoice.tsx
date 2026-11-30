import type { RendererProps } from "./types";

export function MultipleChoice({ activity, busy, onAnswer }: RendererProps<"multiple_choice">) {
  return (
    <div className="options">
      {activity.payload.options.map((o) => (
        <button key={o.id} disabled={busy} onClick={() => onAnswer(o.id)}>
          <span className="option-id">{o.id}.</span> {o.display}
        </button>
      ))}
    </div>
  );
}
