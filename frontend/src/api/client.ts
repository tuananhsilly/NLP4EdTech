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

// --- learning sessions (M5) ---------------------------------------------------------------
export type SessionView = Schemas["SessionView"];
export type FeedbackView = Schemas["FeedbackView"];
export type PublicActivity = Schemas["PublicActivity"];

async function sessionCall(
  url: string,
  init: RequestInit,
  fetchFn: typeof fetch,
): Promise<SessionView> {
  let response: Response;
  try {
    response = await fetchFn(url, init);
  } catch {
    throw new ApiError("Không kết nối được máy chủ. Em thử lại sau nhé.");
  }
  if (response.status === 404) {
    throw new ApiError("Không tìm thấy buổi học. Em bắt đầu buổi mới nhé.");
  }
  if (response.status === 503) {
    throw new ApiError("Máy chủ chưa sẵn sàng. Em thử lại sau nhé.");
  }
  if (!response.ok) {
    throw new ApiError(`Có lỗi xảy ra (mã ${response.status}). Em thử lại sau nhé.`);
  }
  return (await response.json()) as SessionView;
}

export function startSession(fetchFn: typeof fetch = fetch): Promise<SessionView> {
  return sessionCall("/api/sessions", { method: "POST" }, fetchFn);
}

export function getSession(id: string, fetchFn: typeof fetch = fetch): Promise<SessionView> {
  return sessionCall(`/api/sessions/${encodeURIComponent(id)}`, { method: "GET" }, fetchFn);
}

export function submitResponse(
  id: string,
  activityId: string,
  answer: string,
  fetchFn: typeof fetch = fetch,
): Promise<SessionView> {
  const body: Schemas["ResponseRequest"] = { activity_id: activityId, answer };
  return sessionCall(
    `/api/sessions/${encodeURIComponent(id)}/responses`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    fetchFn,
  );
}
