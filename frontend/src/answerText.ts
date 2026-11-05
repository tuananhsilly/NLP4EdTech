// Pure helpers for showing an answer; kept out of the components so they are tested without a DOM.

export type Segment = { kind: "text"; text: string } | { kind: "cite"; n: number };

const CITATION = /\[(\d+)\]/g;

/** Splits text_vi into plain text and [n] markers. Only n with a source becomes a citation;
 * any other "[n]" stays text (the backend already removes such markers). */
export function splitCitations(text: string, sources: number): Segment[] {
  const segments: Segment[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const n = Number(match[1]);
    if (n < 1 || n > sources) {
      continue;
    }
    if (match.index > last) {
      segments.push({ kind: "text", text: text.slice(last, match.index) });
    }
    segments.push({ kind: "cite", n });
    last = match.index + match[0].length;
  }
  if (last < text.length) {
    segments.push({ kind: "text", text: text.slice(last) });
  }
  return segments;
}

export type AttributionPart = { kind: "text"; text: string } | { kind: "link"; href: string };

const HTTPS_URL = /https:\/\/[^\s<>"]+/g;

/** Splits an attribution sentence so its https links can be shown as links. Nothing but
 * https URLs is ever turned into an href. */
export function splitLinks(text: string): AttributionPart[] {
  const parts: AttributionPart[] = [];
  let last = 0;
  for (const match of text.matchAll(HTTPS_URL)) {
    if (match.index > last) {
      parts.push({ kind: "text", text: text.slice(last, match.index) });
    }
    parts.push({ kind: "link", href: match[0] });
    last = match.index + match[0].length;
  }
  if (last < text.length) {
    parts.push({ kind: "text", text: text.slice(last) });
  }
  return parts;
}

/** Vietnamese decimal comma (rules/frontend.md): 0.7123 → "0,712". */
export function formatDecimal(value: number, maxDigits = 3): string {
  return new Intl.NumberFormat("vi-VN", { maximumFractionDigits: maxDigits }).format(value);
}
