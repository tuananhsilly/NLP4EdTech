import type { SessionView } from "../api/client";

export type Activity = NonNullable<SessionView["activity"]>;
export type ActivityOf<T extends Activity["type"]> = Extract<Activity, { type: T }>;

/** What a renderer gets: its spec, whether a request is running, and how to submit. */
export type RendererProps<T extends Activity["type"]> = {
  activity: ActivityOf<T>;
  busy: boolean;
  onAnswer: (answer: string | string[]) => void;
};

/** "7/4", "3" or "0" as sent by the API (Python Fraction) → numerator and denominator. */
export function parseFraction(text: string): { num: number; den: number } {
  const [num, den = "1"] = text.split("/");
  return { num: Number(num), den: Number(den) };
}
