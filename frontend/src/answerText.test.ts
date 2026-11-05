import { describe, expect, test } from "vitest";

import { formatDecimal, splitCitations, splitLinks } from "./answerText";

describe("splitCitations", () => {
  test("text and citations alternate in order", () => {
    expect(splitCitations("Nhân tử với tử [2], mẫu với mẫu [1].", 2)).toEqual([
      { kind: "text", text: "Nhân tử với tử " },
      { kind: "cite", n: 2 },
      { kind: "text", text: ", mẫu với mẫu " },
      { kind: "cite", n: 1 },
      { kind: "text", text: "." },
    ]);
  });

  test("adjacent citations and citations at both ends", () => {
    expect(splitCitations("[1]Đúng [1][2]", 2)).toEqual([
      { kind: "cite", n: 1 },
      { kind: "text", text: "Đúng " },
      { kind: "cite", n: 1 },
      { kind: "cite", n: 2 },
    ]);
  });

  test("a number without a source stays text", () => {
    expect(splitCitations("Xem [3] và [0] và [2]", 2)).toEqual([
      { kind: "text", text: "Xem [3] và [0] và " },
      { kind: "cite", n: 2 },
    ]);
  });

  test("text without citations is one segment, empty text none", () => {
    expect(splitCitations("Chào em!", 0)).toEqual([{ kind: "text", text: "Chào em!" }]);
    expect(splitCitations("", 3)).toEqual([]);
  });
});

describe("splitLinks", () => {
  test("only the https URL becomes a link", () => {
    expect(
      splitLinks('Content adapted from "Prealgebra 2e" by OpenStax. https://openstax.org/b x'),
    ).toEqual([
      { kind: "text", text: 'Content adapted from "Prealgebra 2e" by OpenStax. ' },
      { kind: "link", href: "https://openstax.org/b" },
      { kind: "text", text: " x" },
    ]);
  });

  test("other schemes are never links", () => {
    for (const text of ["javascript:alert(1)", "http://example.org", "data:text/html,x"]) {
      expect(splitLinks(text)).toEqual([{ kind: "text", text }]);
    }
  });
});

test("decimals use the Vietnamese comma", () => {
  expect(formatDecimal(0.7123)).toBe("0,712");
  expect(formatDecimal(1.2)).toBe("1,2");
  expect(formatDecimal(1.234, 1)).toBe("1,2");
});
