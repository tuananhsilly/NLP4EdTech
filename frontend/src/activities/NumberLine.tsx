import { type KeyboardEvent, useState } from "react";

import { type RendererProps, parseFraction } from "./types";

const W = 640;
const PAD = 30;
const Y = 60;

/** A number line from `start` to `end` with a tick every 1/ticks_per_unit; the student picks a
 * tick. The chosen value is not printed, so the line still has to be read. */
export function NumberLine({ activity, busy, onAnswer }: RendererProps<"number_line">) {
  const { ticks_per_unit: den } = activity.payload;
  const start = parseFraction(activity.payload.start);
  const end = parseFraction(activity.payload.end);
  // start and end are whole numbers in every template; ticks are counted from start
  const first = (start.num / start.den) * den;
  const count = Math.round((end.num / end.den - start.num / start.den) * den);
  const x = (k: number) => PAD + (k / count) * (W - 2 * PAD);
  const [picked, setPicked] = useState<number | null>(null);

  function onKey(event: KeyboardEvent) {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      const step = event.key === "ArrowRight" ? 1 : -1;
      setPicked((p) => Math.min(count, Math.max(0, (p ?? 0) + step)));
    }
  }

  return (
    <div className="manipulative">
      <svg
        className="number-line"
        viewBox={`0 0 ${W} 110`}
        role="slider"
        aria-label="Trục số: dùng phím mũi tên trái, phải hoặc bấm vào một vạch"
        aria-valuemin={0}
        aria-valuemax={count}
        aria-valuenow={picked ?? 0}
        aria-valuetext={picked === null ? "chưa chọn" : `vạch thứ ${picked}`}
        tabIndex={0}
        onKeyDown={onKey}
      >
        <line x1={PAD} y1={Y} x2={W - PAD} y2={Y} className="axis" />
        {Array.from({ length: count + 1 }, (_, k) => {
          const whole = (first + k) % den === 0;
          return (
            <g key={k} onClick={() => setPicked(k)} className="tick">
              <rect x={x(k) - 8} y={Y - 25} width={16} height={50} className="hit" />
              <line x1={x(k)} y1={Y - (whole ? 14 : 8)} x2={x(k)} y2={Y + (whole ? 14 : 8)} />
              {whole && (
                <text x={x(k)} y={Y + 38} textAnchor="middle">
                  {(first + k) / den}
                </text>
              )}
            </g>
          );
        })}
        {picked !== null && <circle cx={x(picked)} cy={Y} r={8} className="marker" />}
      </svg>
      <button
        className="primary"
        disabled={busy || picked === null}
        onClick={() => picked !== null && onAnswer(`${first + picked}/${den}`)}
      >
        Nộp
      </button>
    </div>
  );
}
