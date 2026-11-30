import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, test, vi } from "vitest";

import { AskPage as App } from "./AskPage";
import type { AskResponse, Source } from "./api/client";

const ATTRIBUTION =
  'Content adapted from "Prealgebra 2e" by OpenStax, licensed under CC BY-NC-SA 4.0. ' +
  "https://openstax.org/details/books/prealgebra-2e";

function source(n: number, section: string, text: string): Source {
  return {
    n,
    chunk_id: `m1:${n}`,
    section_title: section,
    text,
    attribution: ATTRIBUTION,
    license: "CC BY-NC-SA 4.0",
  };
}

const ANSWERED: AskResponse = {
  status: "answered",
  reason: null,
  text_vi: "Em nhân tử với tử [2] và mẫu với mẫu [1].\nVí dụ: 1/2 × 3/4 = 3/8 [2].",
  cited: [2, 1],
  sources: [
    source(1, "Multiply Fractions", "Multiply the denominators."),
    source(2, "Fraction Multiplication", "Multiply the numerators."),
    source(3, "Uncited Section", "Not cited."),
  ],
  flags: [{ kind: "uncited_sentence", detail: "Chúc em học tốt nhé!" }],
  top_cosine: 0.7123,
  prompt_version: "v1",
  latency_ms: 1234,
};

const REFUSED: AskResponse = {
  status: "refused",
  reason: "not_in_sources",
  text_vi: "Các đoạn sách chưa trả lời được câu này.\nEm có thể đọc:\n- Compare Fractions",
  cited: [],
  sources: [source(1, "Compare Fractions", "To compare fractions...")],
  flags: [],
  top_cosine: 0.6,
  prompt_version: "v1",
  latency_ms: 900,
};

function serve(...responses: Array<AskResponse | number>) {
  const fetchFn = vi.fn();
  for (const r of responses) {
    fetchFn.mockResolvedValueOnce(
      typeof r === "number"
        ? new Response("{}", { status: r })
        : new Response(JSON.stringify(r), { status: 200 }),
    );
  }
  vi.stubGlobal("fetch", fetchFn);
  return fetchFn;
}

async function askQuestion(question: string) {
  fireEvent.change(screen.getByLabelText("Câu hỏi của em"), { target: { value: question } });
  fireEvent.click(screen.getByRole("button", { name: "Hỏi" }));
  await screen.findByTestId("result");
}

afterEach(() => {
  vi.unstubAllGlobals();
});

test("the page has a title", () => {
  render(<App />);
  expect(screen.getByRole("heading", { level: 2 }).textContent).toBe("Hỏi đáp về phân số");
});

describe("an answer", () => {
  test("shows its text with one button per citation", async () => {
    const fetchFn = serve(ANSWERED);
    render(<App />);
    await askQuestion("Nhân phân số thế nào?");
    expect(fetchFn).toHaveBeenCalledOnce();
    const answer = screen.getByTestId("answer-text");
    expect(answer.textContent).toContain("Em nhân tử với tử [2] và mẫu với mẫu [1].");
    const cites = within(answer).getAllByRole("button");
    expect(cites.map((b) => b.textContent)).toEqual(["[2]", "[1]", "[2]"]);
  });

  test("a citation opens its source with the English text and the attribution link", async () => {
    serve(ANSWERED);
    render(<App />);
    await askQuestion("q");
    expect(screen.queryByTestId("source-panel")).toBeNull();
    fireEvent.click(within(screen.getByTestId("answer-text")).getAllByRole("button")[0]!);
    const panel = screen.getByTestId("source-panel");
    expect(within(panel).getByRole("heading").textContent).toBe("[2] Fraction Multiplication");
    const passage = within(panel).getByText("Multiply the numerators.");
    expect(passage.getAttribute("lang")).toBe("en");
    const link = within(panel).getByRole("link");
    expect(link.getAttribute("href")).toBe("https://openstax.org/details/books/prealgebra-2e");
    expect(panel.textContent).toContain("CC BY-NC-SA 4.0");
  });

  test("shows the attribution of its sources once, without a click", async () => {
    serve(ANSWERED);
    render(<App />);
    await askQuestion("q");
    expect(screen.queryByTestId("source-panel")).toBeNull();
    const notice = screen.getByTestId("attributions");
    expect(within(notice).getAllByRole("listitem")).toHaveLength(1);
    expect(notice.textContent).toContain("CC BY-NC-SA 4.0");
    const link = within(notice).getByRole("link");
    expect(link.getAttribute("href")).toBe("https://openstax.org/details/books/prealgebra-2e");
  });

  test("the list of sources holds the cited ones only, in citation order", async () => {
    serve(ANSWERED);
    render(<App />);
    await askQuestion("q");
    const list = screen.getByRole("list", { name: "Nguồn" });
    expect(within(list).getAllByRole("button").map((b) => b.textContent)).toEqual([
      "[2] Fraction Multiplication",
      "[1] Multiply Fractions",
    ]);
  });

  test("technical details use the Vietnamese decimal comma", async () => {
    serve(ANSWERED);
    render(<App />);
    await askQuestion("q");
    const details = screen.getByTestId("details");
    expect(details.textContent).toContain("0,712");
    expect(details.textContent).toContain("1,2 s");
    expect(details.textContent).toContain("uncited_sentence: Chúc em học tốt nhé!");
  });
});

test("markup from the server is shown as text, never as HTML", async () => {
  const evil = "<b>x</b><img src=x onerror=alert(1)> [1]";
  serve({
    ...ANSWERED,
    text_vi: evil,
    sources: [{ ...source(1, "<i>S</i>", "<script>alert(1)</script>"), attribution: "<a>z</a>" }],
    cited: [1],
  });
  const { container } = render(<App />);
  await askQuestion("q");
  fireEvent.click(within(screen.getByTestId("answer-text")).getByRole("button"));
  expect(screen.getByTestId("answer-text").textContent).toBe(evil);
  for (const tag of ["b", "img", "i", "script", "a"]) {
    expect(container.querySelector(tag), tag).toBeNull();
  }
});

test("a refusal shows its message, its reason and the passages found", async () => {
  serve(REFUSED);
  render(<App />);
  await askQuestion("So sánh phân số?");
  const result = screen.getByTestId("result");
  expect(result.className).toContain("refused");
  expect(screen.getByTestId("answer-text").textContent).toBe(REFUSED.text_vi);
  expect(within(screen.getByTestId("answer-text")).queryByRole("button")).toBeNull();
  expect(result.textContent).toContain("Tài liệu tìm được chưa trả lời được câu này");
  expect(screen.getByTestId("attributions").textContent).toContain("CC BY-NC-SA 4.0");
  fireEvent.click(screen.getByRole("button", { name: "[1] Compare Fractions" }));
  expect(screen.getByTestId("source-panel").textContent).toContain("To compare fractions...");
});

test("a server error is shown instead of an answer", async () => {
  serve(503);
  render(<App />);
  fireEvent.change(screen.getByLabelText("Câu hỏi của em"), { target: { value: "q" } });
  fireEvent.click(screen.getByRole("button", { name: "Hỏi" }));
  expect((await screen.findByRole("alert")).textContent).toContain("Máy chủ chưa sẵn sàng");
  expect(screen.queryByTestId("result")).toBeNull();
});

test("the button is disabled while waiting and for an empty question", async () => {
  serve(ANSWERED);
  render(<App />);
  const button = screen.getByRole("button", { name: "Hỏi" });
  expect(button).toHaveProperty("disabled", true);
  fireEvent.change(screen.getByLabelText("Câu hỏi của em"), { target: { value: "q" } });
  expect(button).toHaveProperty("disabled", false);
  fireEvent.click(button);
  expect(screen.getByRole("button", { name: "Đang trả lời…" })).toHaveProperty("disabled", true);
  await screen.findByTestId("result");
});

test("a new answer closes the source opened for the previous one", async () => {
  serve(ANSWERED, ANSWERED);
  render(<App />);
  await askQuestion("q1");
  fireEvent.click(within(screen.getByTestId("answer-text")).getAllByRole("button")[0]!);
  expect(screen.getByTestId("source-panel")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Hỏi" }));
  await screen.findByRole("button", { name: "Hỏi" });
  expect(screen.queryByTestId("source-panel")).toBeNull();
});
