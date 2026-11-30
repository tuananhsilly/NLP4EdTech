import { useState } from "react";

import { FractionModel } from "./FractionModel";
import { MultipleChoice } from "./MultipleChoice";
import { NumberLine } from "./NumberLine";
import { NumericInput } from "./NumericInput";
import { Ordering } from "./Ordering";
import { StepByStep } from "./StepByStep";
import type { Activity } from "./types";

type Props = {
  activity: Activity;
  busy: boolean;
  onAnswer: (answer: string | string[]) => void;
};

/** Prompt, the renderer of the activity's type, and hints revealed one level at a time. */
export function ActivityView({ activity, busy, onAnswer }: Props) {
  const [shownHints, setShownHints] = useState(0);
  const hints = activity.hints ?? [];
  const common = { busy, onAnswer };
  return (
    <div className="activity" data-type={activity.type}>
      <p className="prompt">{activity.prompt_vi}</p>
      {activity.type === "multiple_choice" && <MultipleChoice activity={activity} {...common} />}
      {activity.type === "numeric_input" && <NumericInput activity={activity} {...common} />}
      {activity.type === "step_by_step" && <StepByStep activity={activity} {...common} />}
      {activity.type === "number_line" && <NumberLine activity={activity} {...common} />}
      {activity.type === "fraction_model" && <FractionModel activity={activity} {...common} />}
      {activity.type === "ordering" && <Ordering activity={activity} {...common} />}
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
