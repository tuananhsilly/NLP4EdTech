import { useState } from "react";

import type { AskResponse, Source } from "../api/client";
import { splitCitations } from "../answerText";
import { STATUS_LABEL } from "../labels";
import { Attribution } from "./Attribution";
import { DetailsPanel } from "./DetailsPanel";
import { SourcePanel } from "./SourcePanel";

/** One answer. Every string from the server is rendered as text (JSX escapes it). */
export function AnswerView({ result }: { result: AskResponse }) {
  const [open, setOpen] = useState<number | null>(null);
  const answered = result.status === "answered";
  const bySource = new Map(result.sources.map((s) => [s.n, s]));
  // An answer lists the sources it cites; a refusal or fallback lists every passage found
  const listed: Source[] = answered
    ? result.cited.flatMap((n) => bySource.get(n) ?? [])
    : result.sources;
  // CC BY-NC-SA: the listed passages' attributions stay visible, each sentence once
  const attributions = [...new Set(listed.map((s) => s.attribution))];
  const opened = open === null ? undefined : bySource.get(open);
  const toggle = (n: number) => setOpen(open === n ? null : n);
  const label = STATUS_LABEL[result.status];

  return (
    <article className={`result ${result.status}`} data-testid="result">
      {label !== null && <p className="badge">{label}</p>}
      <p className="answer-text" data-testid="answer-text">
        {answered
          ? splitCitations(result.text_vi, result.sources.length).map((seg, i) =>
              seg.kind === "text" ? (
                <span key={i}>{seg.text}</span>
              ) : (
                <button
                  key={i}
                  type="button"
                  className="cite"
                  aria-expanded={open === seg.n}
                  onClick={() => toggle(seg.n)}
                >
                  [{seg.n}]
                </button>
              ),
            )
          : result.text_vi}
      </p>
      {listed.length > 0 && (
        <>
          <h2>{answered ? "Nguồn" : "Các đoạn sách đã tìm"}</h2>
          <ul className="sources" aria-label={answered ? "Nguồn" : "Các đoạn sách đã tìm"}>
            {listed.map((s) => (
              <li key={s.n}>
                <button type="button" aria-expanded={open === s.n} onClick={() => toggle(s.n)}>
                  [{s.n}] {s.section_title}
                </button>
              </li>
            ))}
          </ul>
          <ul className="attribution" data-testid="attributions" aria-label="Ghi công nguồn">
            {attributions.map((a) => (
              <li key={a}>
                <Attribution text={a} />
              </li>
            ))}
          </ul>
        </>
      )}
      {opened !== undefined && <SourcePanel source={opened} />}
      <DetailsPanel result={result} />
    </article>
  );
}
