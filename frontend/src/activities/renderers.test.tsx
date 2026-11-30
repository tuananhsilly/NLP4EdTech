import { fireEvent, render, screen } from "@testing-library/react";
import { expect, test, vi } from "vitest";

import { ActivityView } from "./ActivityView";
import type { Activity } from "./types";

const BASE = {
  spec_version: "0.1" as const,
  id: "x",
  skill_ids: ["frac.concept"],
  difficulty: 1,
  hints: [],
  grounding: [],
  provenance: { generator: "template" as const, template_id: "t" },
};

function show(activity: Activity) {
  const onAnswer = vi.fn();
  render(<ActivityView activity={activity} busy={false} onAnswer={onAnswer} />);
  return onAnswer;
}

test("fraction model: clicking parts shades them and submits the count", () => {
  const onAnswer = show({
    ...BASE,
    type: "fraction_model",
    prompt_vi: "Tô màu 2/4.",
    problem: null,
    payload: { shape: "circle", parts: 4 },
  } as Activity);
  const parts = screen.getAllByRole("checkbox");
  expect(parts).toHaveLength(4);
  fireEvent.click(parts[0]!);
  fireEvent.keyDown(parts[2]!, { key: " " });
  fireEvent.click(parts[0]!); // unshade
  expect(screen.getByText("Em đã tô 1 phần.")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Nộp" }));
  expect(onAnswer).toHaveBeenCalledWith("1");
});

test("number line: a tick is picked by click or arrow keys, sent as k/den", () => {
  const onAnswer = show({
    ...BASE,
    type: "number_line",
    prompt_vi: "Đặt 7/4.",
    problem: null,
    payload: { start: "0", end: "2", ticks_per_unit: 4 },
  } as Activity);
  const submit = screen.getByRole("button", { name: "Nộp" });
  expect((submit as HTMLButtonElement).disabled).toBe(true);
  const slider = screen.getByRole("slider");
  expect(slider.getAttribute("aria-valuemax")).toBe("8");
  fireEvent.keyDown(slider, { key: "ArrowRight" });
  fireEvent.keyDown(slider, { key: "ArrowRight" });
  fireEvent.keyDown(slider, { key: "ArrowLeft" });
  fireEvent.click(submit);
  expect(onAnswer).toHaveBeenLastCalledWith("1/4");
  fireEvent.click(document.querySelectorAll(".number-line .tick")[7]!);
  fireEvent.click(submit);
  expect(onAnswer).toHaveBeenLastCalledWith("7/4");
});

test("ordering: up and down buttons reorder, the ids are submitted", () => {
  const onAnswer = show({
    ...BASE,
    type: "ordering",
    prompt_vi: "Xếp từ bé đến lớn.",
    problem: null,
    payload: {
      items: [
        { id: "A", display: "3/4" },
        { id: "B", display: "1/4" },
        { id: "C", display: "2/4" },
      ],
      direction: "asc",
    },
  } as Activity);
  fireEvent.click(screen.getByRole("button", { name: "Đưa 1/4 lên" }));
  fireEvent.click(screen.getByRole("button", { name: "Đưa 3/4 xuống" }));
  expect(screen.getByText("Thứ tự của em: 1/4 < 2/4 < 3/4")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Nộp" }));
  expect(onAnswer).toHaveBeenCalledWith(["B", "C", "A"]);
});

test("step by step: each step opens after the previous one, all are submitted", () => {
  const onAnswer = show({
    ...BASE,
    type: "step_by_step",
    prompt_vi: "Tính 1/2 + 1/3 theo từng bước.",
    problem: { op: "add", operands: ["1/2", "1/3"] },
    payload: {
      steps: [
        { prompt_vi: "Mẫu số chung?", expected_form: "integer" },
        { prompt_vi: "Kết quả?", expected_form: "fraction" },
      ],
    },
  } as Activity);
  const second = screen.getByLabelText("Kết quả?") as HTMLInputElement;
  expect(second.disabled).toBe(true);
  fireEvent.change(screen.getByLabelText("Mẫu số chung?"), { target: { value: "6" } });
  expect(second.disabled).toBe(false);
  fireEvent.change(second, { target: { value: " 5/6 " } });
  fireEvent.click(screen.getByRole("button", { name: "Nộp" }));
  expect(onAnswer).toHaveBeenCalledWith(["6", "5/6"]);
});

test("hints are revealed one level at a time", () => {
  show({
    ...BASE,
    type: "numeric_input",
    prompt_vi: "Tính 1/2 + 1/3.",
    problem: { op: "add", operands: ["1/2", "1/3"] },
    hints: [
      { level: 1, text_vi: "Quy đồng." },
      { level: 2, text_vi: "Mẫu số chung là bội chung." },
    ],
    payload: { expected_form: "fraction", accept_unsimplified: false },
  } as Activity);
  fireEvent.click(screen.getByRole("button", { name: "Xem gợi ý 1" }));
  expect(screen.getByText("Gợi ý 1: Quy đồng.")).toBeTruthy();
  expect(screen.queryByText(/Gợi ý 2:/)).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Xem gợi ý 2" }));
  expect(screen.getByText("Gợi ý 2: Mẫu số chung là bội chung.")).toBeTruthy();
});
