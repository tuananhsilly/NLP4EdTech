import type { Source } from "../api/client";
import { Attribution } from "./Attribution";

/** One passage of the knowledge base, always with its attribution (CC BY-NC-SA 4.0). */
export function SourcePanel({ source }: { source: Source }) {
  return (
    <section className="source-panel" data-testid="source-panel">
      <h3>
        [{source.n}] {source.section_title}
      </h3>
      <blockquote lang="en">{source.text}</blockquote>
      <p className="attribution">
        <Attribution text={source.attribution} />
      </p>
    </section>
  );
}
