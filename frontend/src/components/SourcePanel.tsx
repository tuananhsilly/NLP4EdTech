import type { Source } from "../api/client";
import { splitLinks } from "../answerText";

/** One passage of the knowledge base, always with its attribution (CC BY-NC-SA 4.0). */
export function SourcePanel({ source }: { source: Source }) {
  return (
    <section className="source-panel" data-testid="source-panel">
      <h3>
        [{source.n}] {source.section_title}
      </h3>
      <blockquote lang="en">{source.text}</blockquote>
      <p className="attribution">
        {splitLinks(source.attribution).map((part, i) =>
          part.kind === "link" ? (
            <a key={i} href={part.href} target="_blank" rel="noreferrer">
              {part.href}
            </a>
          ) : (
            <span key={i}>{part.text}</span>
          ),
        )}
      </p>
    </section>
  );
}
