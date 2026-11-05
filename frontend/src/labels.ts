// Vietnamese labels for the backend's enums. Record<…> makes `npm run typecheck` fail when the
// backend adds a value that has no label yet.
import type { AskResponse, Reason } from "./api/client";

export const STATUS_LABEL: Record<AskResponse["status"], string | null> = {
  answered: null,
  refused: "Chưa trả lời",
  fallback: "Câu trả lời dự phòng",
};

export const REASON_LABEL: Record<Reason, string> = {
  invalid_question: "Câu hỏi trống hoặc quá dài",
  out_of_scope: "Ngoài phạm vi tài liệu (độ giống thấp hơn ngưỡng τ, không gọi mô hình ngôn ngữ)",
  not_in_sources: "Tài liệu tìm được chưa trả lời được câu này",
  llm_error: "Lỗi khi gọi mô hình ngôn ngữ",
  arithmetic: "Câu trả lời có phép tính sai nên bị chặn",
  no_citation: "Câu trả lời không có trích dẫn hợp lệ nên bị chặn",
};
