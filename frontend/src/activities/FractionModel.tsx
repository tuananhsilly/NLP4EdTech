import { type KeyboardEvent, useState } from "react";

import type { RendererProps } from "./types";

const SIZE = 220;
const R = 100;
const C = SIZE / 2;

/** Path of sector `i` of a circle cut in `n` equal parts, starting at 12 o'clock. */
function sector(i: number, n: number): string {
  const a0 = (2 * Math.PI * i) / n - Math.PI / 2;
  const a1 = (2 * Math.PI * (i + 1)) / n - Math.PI / 2;
  const [x0, y0] = [C + R * Math.cos(a0), C + R * Math.sin(a0)];
  const [x1, y1] = [C + R * Math.cos(a1), C + R * Math.sin(a1)];
  const large = a1 - a0 > Math.PI ? 1 : 0;
  return `M ${C} ${C} L ${x0} ${y0} A ${R} ${R} 0 ${large} 1 ${x1} ${y1} Z`;
}

function bar(i: number, n: number): string {
  const w = 300 / n;
  return `M ${10 + i * w} 10 h ${w} v 80 h ${-w} Z`;
}

/** Shade parts of a circle or a bar by clicking (or Space/Enter); submits the shaded count. */
export function FractionModel({ activity, busy, onAnswer }: RendererProps<"fraction_model">) {
  const { shape, parts } = activity.payload;
  const [shaded, setShaded] = useState<boolean[]>(() => Array<boolean>(parts).fill(false));
  const count = shaded.filter(Boolean).length;

  function toggle(i: number) {
    setShaded((s) => s.map((v, j) => (j === i ? !v : v)));
  }
  function onKey(event: KeyboardEvent, i: number) {
    if (event.key === " " || event.key === "Enter") {
      event.preventDefault();
      toggle(i);
    }
  }

  return (
    <div className="manipulative">
      <svg
        className="fraction-model"
        viewBox={shape === "circle" ? `0 0 ${SIZE} ${SIZE}` : "0 0 320 100"}
        role="group"
        aria-label={`Hình chia thành ${parts} phần bằng nhau`}
      >
        {shaded.map((on, i) => (
          <path
            key={i}
            d={shape === "circle" ? sector(i, parts) : bar(i, parts)}
            className={on ? "part shaded" : "part"}
            role="checkbox"
            aria-checked={on}
            aria-label={`Phần ${i + 1}`}
            tabIndex={0}
            onClick={() => toggle(i)}
            onKeyDown={(e) => onKey(e, i)}
          />
        ))}
      </svg>
      <p className="muted">Em đã tô {count} phần.</p>
      <button className="primary" disabled={busy} onClick={() => onAnswer(String(count))}>
        Nộp
      </button>
    </div>
  );
}
