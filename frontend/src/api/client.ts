// The one call the M6a page makes. Types come from the generated schema (rules/frontend.md):
// a field renamed in the backend breaks `npm run typecheck`, not the page at run time.
import type { components } from "./schema";

type Schemas = components["schemas"];
export type AskRequest = Schemas["AskRequest"];
export type AskResponse = Schemas["AskResponse"];
export type Source = Schemas["SourceOut"];
export type Reason = Schemas["Reason"];

/** A failure to get an answer at all; its message is shown to the student as is. */
export class ApiError extends Error {}

export async function ask(question: string, fetchFn: typeof fetch = fetch): Promise<AskResponse> {
  const body: AskRequest = { question };
  let response: Response;
  try {
    response = await fetchFn("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Không kết nối được máy chủ. Em thử lại sau nhé.");
  }
  if (response.status === 503) {
    throw new ApiError("Máy chủ chưa sẵn sàng. Em thử lại sau nhé.");
  }
  if (!response.ok) {
    throw new ApiError(`Có lỗi xảy ra (mã ${response.status}). Em thử lại sau nhé.`);
  }
  return (await response.json()) as AskResponse;
}
