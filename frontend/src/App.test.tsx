import { fireEvent, render, screen } from "@testing-library/react";
import { expect, test } from "vitest";

import { App } from "./App";

test("practice is the first tab and the ask page is one click away", () => {
  render(<App />);
  expect(screen.getByRole("button", { name: "Bắt đầu học" })).toBeTruthy();
  fireEvent.click(screen.getByRole("tab", { name: "Hỏi đáp" }));
  expect(screen.getByRole("tab", { name: "Hỏi đáp" }).getAttribute("aria-selected")).toBe("true");
  expect(screen.getByLabelText("Câu hỏi của em")).toBeTruthy();
});
