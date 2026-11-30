import { describe, expect, test, vi } from "vitest";

import { ApiError, ask } from "./client";

function respond(status: number, body: unknown): typeof fetch {
  return vi.fn(async () => new Response(JSON.stringify(body), { status })) as typeof fetch;
}

describe("ask", () => {
  test("posts the question as JSON and returns the answer", async () => {
    const answer = { status: "refused", reason: "out_of_scope", text_vi: "Không có." };
    const fetchFn = respond(200, answer);
    await expect(ask("Thủ đô?", fetchFn)).resolves.toEqual(answer);
    expect(fetchFn).toHaveBeenCalledWith("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: "Thủ đô?" }),
    });
  });

  test.each([
    [503, "Máy chủ chưa sẵn sàng"],
    [500, "mã 500"],
    [422, "mã 422"],
  ])("status %i is an ApiError", async (status, message) => {
    const error = await ask("q", respond(status, { detail: "x" })).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).message).toContain(message);
  });

  test("a network failure is an ApiError", async () => {
    const fetchFn = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    }) as typeof fetch;
    await expect(ask("q", fetchFn)).rejects.toThrow("Không kết nối được máy chủ");
  });
});
