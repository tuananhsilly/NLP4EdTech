# Trợ lý hỏi đáp Phân số (demo RAG, M6a)

Khóa luận tốt nghiệp, đề tài ứng dụng: AI Agent hỗ trợ học sinh lớp 4–6 luyện **phân số**. Repo này hiện chứa phần đã làm trước theo yêu cầu của giảng viên hướng dẫn: **pipeline RAG hỏi đáp có trích dẫn**. Học sinh hỏi bằng tiếng Việt; hệ thống tìm đoạn sách trong kho tri thức tiếng Anh (OpenStax *Prealgebra 2e*) và trả lời bằng tiếng Việt, mỗi ý có số `[n]` trỏ về đoạn sách gốc.

Phần thích ứng (bài tập tương tác, chấm bài, mô hình học sinh) thuộc các milestone sau, chưa có trong repo.

## Pipeline

```
câu hỏi tiếng Việt
  → chuẩn hóa thuật ngữ + mở rộng truy vấn bằng bảng thuật ngữ Anh–Việt
  → tìm kiếm lai: dense (BGE-M3, pgvector) + lexical (full-text Postgres), gộp bằng RRF
  → ngưỡng τ trên cosine: dưới ngưỡng thì từ chối, không gọi LLM
  → dựng context: 5 đoạn sách đánh số [1]..[5] + bảng thuật ngữ
  → LLM (Gemini) viết câu trả lời có trích dẫn, hoặc báo "nguồn không đủ"
  → kiểm tra bằng code: trích dẫn hợp lệ, tính lại mọi đẳng thức phân số, thuật ngữ chuẩn
  → câu trả lời / từ chối / câu trả lời dự phòng kèm danh sách mục sách
```

Nguyên tắc: LLM chỉ xử lý ngôn ngữ. Từ chối, kiểm tra trích dẫn và kiểm tra số học là code tất định. Lỗi của LLM không bao giờ thành câu trả lời sai mà thành câu trả lời dự phòng.

## Yêu cầu

- Linux (đã chạy trên Ubuntu 26.04), Docker với Docker Compose.
- Python 3.12 và [uv](https://docs.astral.sh/uv/); Node.js ≥ 22.12 và npm.
- GPU NVIDIA được khuyến nghị (đã chạy trên RTX 3050 Laptop, 4 GB VRAM). Không có GPU thì model chạy trên CPU (`embedding.device: auto`), chậm hơn.
- RAM: server chiếm khoảng 4 GB. Ổ đĩa: khoảng 6 GB cho môi trường Python, 2,2 GB cho model BGE-M3, 0,4 GB cho sách nguồn.
- Khóa API Gemini (Google AI Studio, gói miễn phí) để trả lời câu hỏi mới. Chế độ demo offline không cần khóa.

## Cài đặt (một lần)

```bash
cp .env.example .env                    # mật khẩu Postgres cho Docker Compose
cp backend/.env.example backend/.env    # DATABASE_URL (cùng mật khẩu), LLM_API_KEY
docker compose up -d                    # Postgres 17 + pgvector
scripts/fetch_sources.sh                # tải sách nguồn (ghim commit, kiểm checksum)

cd backend
uv sync                                 # môi trường Python theo uv.lock
uv run --env-file .env python -m learning_agent.kb.ingest   # chunk → gắn kỹ năng → embed → nạp DB

cd ../frontend
npm ci                                  # cài đúng phiên bản trong package-lock.json
npm run build                           # trang web, FastAPI phục vụ thư mục dist/
```

Lần đầu chạy `kb.ingest` sẽ tải model BGE-M3 (2,2 GB). Có thể đặt `HF_HOME` trong `backend/.env` để lưu model ở ổ khác.

## Chạy demo

```bash
cd backend
uv run --env-file .env python -m learning_agent.api            # trả lời thật, gọi Gemini
uv run --env-file .env python -m learning_agent.api --replay   # demo offline, không cần mạng
```

Mở <http://127.0.0.1:8000>. Server chỉ nghe trên máy này và không có đăng nhập.

- **Trả lời thật:** mỗi câu được trả lời tốn một request Gemini (gói miễn phí). Câu bị ngưỡng τ chặn không tốn request. Gói miễn phí đôi khi trả lỗi 503 hoặc chậm đến khoảng 15 s; khi đó trang hiện câu trả lời dự phòng kèm danh sách mục sách.
- **Demo offline (`--replay`):** phát lại các câu trả lời Gemini đã ghi sẵn cho đúng 6 câu dưới đây. Câu khác nhận câu trả lời dự phòng. Khi trình bày cần nói rõ đây là câu trả lời đã ghi.

Không gõ thông tin cá nhân vào câu hỏi: gói miễn phí của Gemini có thể dùng nội dung gửi lên.

### Kịch bản demo

| Câu hỏi | Kết quả mong đợi | Điều cần chỉ ra |
|---|---|---|
| Muốn nhân hai phân số ta làm thế nào? | Trả lời, trích dẫn mục *Multiply Fractions* | Kho tiếng Anh, câu trả lời tiếng Việt; bấm `[n]` để xem đoạn sách gốc và ghi công |
| Làm sao rút gọn phân số? | Trả lời, dùng thuật ngữ "phân số bằng nhau" | Bảng thuật ngữ Anh–Việt giữ thuật ngữ thống nhất |
| Số nghịch đảo của phân số là gì? | Trả lời, trích định nghĩa *reciprocal* | Mở rộng truy vấn bằng bảng thuật ngữ (model embedding một mình không tìm ra) |
| Làm sao đổi hỗn số thành phân số lớn hơn hoặc bằng 1? | Trả lời theo 3 bước | Quy trình có trích dẫn từng bước |
| Thủ đô của Pháp là gì? | Từ chối ngay (khoảng 0,03 s) | Ngưỡng τ chặn trước khi gọi LLM: không tốn request, LLM không có cơ hội bịa |
| Làm sao giải phương trình x + 5 = 12? | Từ chối "chưa trả lời được", kèm mục sách | Câu "giống Toán" lọt qua τ nhưng LLM nhận ra nguồn không đủ: lớp chặn thứ hai |

Mục "Chi tiết kỹ thuật" dưới mỗi câu trả lời cho biết trạng thái, cosine cao nhất, thời gian và các cờ kiểm tra.

## Kiểm tra

```bash
cd backend
uv run pytest                     # test không gọi LLM thật (record/replay)
uv run ruff check && uv run pyright
uv run --env-file .env python -m learning_agent.eval.retrieval   # đánh giá retrieval trên bộ vàng

cd ../frontend
npm test && npm run typecheck
```

Test cần DB tự bỏ qua khi Postgres không chạy; test dùng model thật tự bỏ qua khi model chưa tải. Nên tắt server trước khi chạy `pytest` (mỗi tiến trình nạp model chiếm khoảng 4 GB RAM).

## Số liệu hiện có (chỉ báo)

- **Retrieval** (bộ vàng 15 ý × tiếng Việt/tiếng Anh, tập test 10 ý): MRR@20 của cấu hình mặc định là 0,56 với câu tiếng Việt và 0,71 với câu tiếng Anh (khoảng tin cậy 95%: 0,33–0,78 và 0,47–0,93).
- **Câu trả lời** (một lượt chạy trên 10 câu test tiếng Việt và 6 câu ngoài phạm vi): 8/10 câu được trả lời, cả 8 có trích dẫn hợp lệ; 2/10 bị từ chối vì sách thiếu nội dung; 6/6 câu ngoài phạm vi bị từ chối.

Đây là số liệu chỉ báo: nhãn bộ vàng chưa có người duyệt, tập test nhỏ, câu trả lời chưa được chấm về nghĩa. Một lỗi đã biết: câu trả lời có thể dịch sai nghĩa đoạn sách mà vẫn qua mọi kiểm tra bằng code (ví dụ "*divide the denominator into the numerator*" bị dịch thành "chia mẫu số cho tử số"). Đánh giá theo từng tầng, kiểm tra bám nguồn và bộ test lớn hơn là nội dung của milestone tiếp theo (M6b).

## Cấu trúc thư mục

```
backend/            Python: src/learning_agent/{domain, mathx, kb, llm, chat, api, eval, db}, tests/
frontend/           React + TypeScript + Vite; kiểu dữ liệu sinh từ OpenAPI của backend
data/               bảng kỹ năng, bảng thuật ngữ, ánh xạ mục sách → kỹ năng, manifest nguồn
eval/datasets/      bộ vàng retrieval
scripts/            tải sách nguồn
docker-compose.yml  Postgres + pgvector
```

Tài liệu thiết kế (kiến trúc, quyết định, tiến độ milestone) nằm ở một repo riêng.

## Nguồn nội dung và giấy phép

Kho tri thức được dựng từ:

> Content adapted from "Prealgebra 2e" by OpenStax, Rice University, licensed under CC BY-NC-SA 4.0. https://openstax.org/details/books/prealgebra-2e

Sách nguồn không được lưu trong repo; `scripts/fetch_sources.sh` tải lại từ GitHub của OpenStax theo commit ghim trong `data/source_manifest.yaml`. Các câu trả lời LLM đã ghi trong `backend/tests/fixtures/llm_replay/chat.answer/` là sản phẩm phái sinh từ sách và được chia sẻ theo cùng giấy phép CC BY-NC-SA 4.0. Trang web hiển thị câu ghi công kèm mỗi đoạn sách được trích dẫn.

Mã nguồn chưa chọn giấy phép.
