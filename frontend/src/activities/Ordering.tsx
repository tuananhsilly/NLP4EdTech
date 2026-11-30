import { useState } from "react";

import type { RendererProps } from "./types";

/** Reorder with up/down buttons: works with a keyboard and on touch screens, no drag library. */
export function Ordering({ activity, busy, onAnswer }: RendererProps<"ordering">) {
  const [order, setOrder] = useState(() => activity.payload.items.map((i) => i.id));
  const display = new Map(activity.payload.items.map((i) => [i.id, i.display]));

  function move(index: number, by: number) {
    setOrder((o) => {
      const next = [...o];
      const [moved] = next.splice(index, 1);
      if (moved !== undefined) next.splice(index + by, 0, moved);
      return next;
    });
  }

  const sign = activity.payload.direction === "asc" ? "<" : ">";
  return (
    <div className="manipulative">
      <ol className="ordering">
        {order.map((id, i) => (
          <li key={id}>
            <span className="item">{display.get(id)}</span>
            <button aria-label={`Đưa ${display.get(id)} lên`} disabled={i === 0} onClick={() => move(i, -1)}>
              ↑
            </button>
            <button
              aria-label={`Đưa ${display.get(id)} xuống`}
              disabled={i === order.length - 1}
              onClick={() => move(i, 1)}
            >
              ↓
            </button>
          </li>
        ))}
      </ol>
      <p className="muted">Thứ tự của em: {order.map((id) => display.get(id)).join(` ${sign} `)}</p>
      <button className="primary" disabled={busy} onClick={() => onAnswer(order)}>
        Nộp
      </button>
    </div>
  );
}
