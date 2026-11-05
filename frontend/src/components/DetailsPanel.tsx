import type { AskResponse } from "../api/client";
import { formatDecimal } from "../answerText";
import { REASON_LABEL } from "../labels";

/** What the pipeline did, for the demo: collapsed by default. */
export function DetailsPanel({ result }: { result: AskResponse }) {
  return (
    <details className="details" data-testid="details">
      <summary>Chi tiết kỹ thuật</summary>
      <dl>
        <dt>Trạng thái</dt>
        <dd>
          {result.status}
          {result.reason !== null && ` (${result.reason}): ${REASON_LABEL[result.reason]}`}
        </dd>
        <dt>Cosine cao nhất</dt>
        <dd>{result.top_cosine === null ? "—" : formatDecimal(result.top_cosine)}</dd>
        <dt>Thời gian</dt>
        <dd>{formatDecimal(result.latency_ms / 1000, 1)} s</dd>
        <dt>Prompt</dt>
        <dd>{result.prompt_version}</dd>
        <dt>Cờ kiểm tra</dt>
        <dd>
          {result.flags.length === 0 ? (
            "không có"
          ) : (
            <ul>
              {result.flags.map((f, i) => (
                <li key={i}>
                  {f.kind}: {f.detail}
                </li>
              ))}
            </ul>
          )}
        </dd>
      </dl>
    </details>
  );
}
