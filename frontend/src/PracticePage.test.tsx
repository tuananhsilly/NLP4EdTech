import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";

import { PracticePage } from "./PracticePage";
import type { SessionView } from "./api/client";

const PROGRESS = [
  {
    skill_id: "frac.add_sub.like_den",
    name_vi: "Cộng, trừ phân số cùng mẫu số",
    p_mastery: 0.3,
    n_evidence: 0,
    mastered: false,
  },
];

function view(over: Partial<SessionView>): SessionView {
  return {
    session_id: "s1",
    activity: {
      spec_version: "0.1",
      id: "t.like.add.mc.000",
      type: "multiple_choice",
      skill_ids: ["frac.add_sub.like_den"],
      difficulty: 1,
      prompt_vi: "Chọn kết quả đúng: 1/5 + 2/5 = ?",
      problem: { op: "add", operands: ["1/5", "2/5"] },
      hints: [{ level: 1, text_vi: "Giữ nguyên mẫu số." }],
      grounding: [],
      payload: {
        options: [
          { id: "A", display: "3/5" },
          { id: "B", display: "3/10" },
        ],
      },
      provenance: { generator: "template", template_id: "t.like.add" },
    } as SessionView["activity"],
    decision: {
      branch: "diagnose",
      skill_id: "frac.add_sub.like_den",
      skill_name_vi: "Cộng, trừ phân số cùng mẫu số",
      reason_vi: "Làm thử vài câu để mình biết em đang ở đâu.",
    },
    feedback: null,
    progress: PROGRESS,
    misconceptions: [],
    answered: 0,
    ...over,
  };
}

const WRONG = view({
  activity: null,
  decision: { branch: "done", skill_id: null, skill_name_vi: null, reason_vi: "Xong rồi!" },
  feedback: {
    correct: false,
    message_vi: "Mẫu số giữ nguyên khi cộng.",
    retry: false,
    form_mismatch: false,
    normalized_answer: "B",
    misconceptions: [
      {
        id: "MC_ADD_NUM_AND_DEN",
        description_vi: "Cộng cả tử số và mẫu số",
        remediation_vi: "Mẫu số giữ nguyên khi cộng.",
        matched: 1,
        active: false,
        resolved: false,
      },
    ],
    solution: "A. 3/5",
  },
  answered: 1,
});

afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
});

function serve(...bodies: SessionView[]) {
  const fetchFn = vi.fn();
  const curriculum = [{ skill_id: "frac.add_sub.like_den", name_vi: "Cộng, trừ cùng mẫu" }];
  fetchFn.mockResolvedValueOnce(new Response(JSON.stringify(curriculum), { status: 200 }));
  for (const body of bodies) {
    fetchFn.mockResolvedValueOnce(new Response(JSON.stringify(body), { status: 200 }));
  }
  return fetchFn as unknown as typeof fetch;
}

test("a session: why this activity, hints, an answer, its feedback, then the next step", async () => {
  const fetchFn = serve(view({}), WRONG);
  render(<PracticePage fetchFn={fetchFn} />);
  const select = await screen.findByLabelText("Bắt đầu từ:");
  fireEvent.change(select, { target: { value: "frac.add_sub.like_den" } });
  fireEvent.click(screen.getByRole("button", { name: "Bắt đầu học" }));
  expect(await screen.findByText("Chọn kết quả đúng: 1/5 + 2/5 = ?")).toBeTruthy();
  expect(fetchFn).toHaveBeenNthCalledWith(2, "/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ skill_id: "frac.add_sub.like_den" }),
  });
  expect(screen.getByLabelText("Vì sao bài này?").textContent).toContain("đang ở đâu");
  fireEvent.click(screen.getByRole("button", { name: "Xem gợi ý 1" }));
  expect(screen.getByText("Gợi ý 1: Giữ nguyên mẫu số.")).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "B. 3/10" }));
  const status = await screen.findByRole("status");
  expect(status.textContent).toContain("Mẫu số giữ nguyên khi cộng.");
  expect(status.textContent).toContain("Cộng cả tử số và mẫu số");
  expect(status.textContent).toContain("Đáp án đúng: A. 3/5");
  expect(fetchFn).toHaveBeenLastCalledWith("/api/sessions/s1/responses", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ activity_id: "t.like.add.mc.000", answer: "B" }),
  });

  fireEvent.click(screen.getByRole("button", { name: "Xem kết quả" }));
  expect(screen.getByLabelText("Vì sao bài này?").textContent).toContain("Xong rồi!");
  expect(screen.getByRole("button", { name: "Bắt đầu buổi mới" })).toBeTruthy();
});
