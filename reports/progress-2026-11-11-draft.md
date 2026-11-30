# BÁO CÁO TIẾN ĐỘ THỰC HIỆN ĐỀ TÀI



## 1. Kết quả đạt được (26/10/2026 – 11/11/2026)

Trong giai đoạn này, em đã đưa pipeline RAG từ mức chạy được trên dòng lệnh thành một demo web hoàn chỉnh. Song song, em xây dựng lõi tất định của vòng học và bộ đánh giá theo từng tầng. Em cũng bổ sung phần minh họa trực quan cho câu hỏi của học sinh.

### 1.1. Demo RAG hỏi đáp có trích dẫn 

Pipeline gồm 7 tầng:
1. Chia đoạn theo cấu trúc sách CNXML/MathML.
2. Gắn 12 kỹ năng và tính embedding BGE-M3 trên GPU.
3. Lưu trong PostgreSQL + pgvector.
4. Chuẩn hóa thuật ngữ Việt → Anh bằng bảng 33 thuật ngữ.
5. Tìm kiếm hybrid: dense ∥ lexical → RRF → ngưỡng từ chối τ.
6. LLM viết câu trả lời tiếng Việt có trích dẫn `[n]`.
7. Code tất định kiểm tra trích dẫn, phép tính và thuật ngữ.

Phần mới trong giai đoạn này:
- **Máy chủ API (FastAPI):** `POST /api/ask` và `GET /api/health`. Các trường hợp từ chối và fallback trả về có cấu trúc. Response chỉ chứa dữ liệu công khai, có Content-Security-Policy.
- **Giao diện React + TypeScript:** bấm `[n]` để mở đoạn sách gốc kèm ghi công. Kiểu dữ liệu được sinh từ OpenAPI, có test chống lệch giữa backend và frontend.


### 1.2. Khởi tạo lõi tất định

- **Spike Interactive Spec :**
  - model Pydantic `InteractiveSpec` / `PublicSpec` cho dạng trắc nghiệm;
  - hàm chấm bằng `Fraction`;
  - test bảo đảm `answer_key` không bao giờ có trong `PublicSpec`.
- **Lõi miền tri thức :**
  - đồ thị kỹ năng mở rộng lên 18 kỹ năng*, không có chu trình;
  - **16 misconception*** viết thành quy tắc, ví dụ "cộng tử với tử, mẫu với mẫu" hoặc "mẫu lớn hơn thì phân số lớn hơn";
  - `mathx.parse` đọc được hỗn số và dấu phẩy thập phân, có kiểm tra round-trip;
  - grader cho `numeric_input` và `multiple_choice`, chẩn đoán loại lỗi sai từ đáp án của học sinh;
  - kiểm thử bằng Hypothesis trên phân số ngẫu nhiên.

### 1.3. Đánh giá theo từng tầng và Advanced RAG 

- **E1, sinh tập test có phiên bản:**
  - quy trình chạy bằng một lệnh: hạn ngạch → chọn chunk nguồn → LLM sinh câu hỏi → lọc tự động → người duyệt → đóng băng;
  - 10 loại câu hỏi: định nghĩa, quy trình, bài tập cần nhiều bài học, câu đa bài, KB không có thông tin, ngoài miền, tiền đề sai, biến thể ngôn ngữ, câu mơ hồ, tấn công;
  - **180 câu***, có datasheet thống kê.
- **E2, chất lượng chunk:** thống kê độ dài và tính trọn vẹn; so sánh chia theo cấu trúc sách với chia theo số token cố định.
- **E3, retrieval:** đánh giá lại trên tập E1; thử RRF có trọng số; chọn lại τ trên tập dev.
- **E4, reranker:** `bge-reranker-v2-m3` chỉ chạy trên tối đa 40 ứng viên của tìm kiếm hybrid, để tránh chậm khi phải rerank hàng trăm chunk.
- **E5, đánh giá câu trả lời:**
  - các chỉ số: từ chối đúng, trích dẫn hợp lệ, groundedness, số học, thuật ngữ, độ trễ, chi phí;
  - judge khác họ model với LLM trả lời, được hiệu chỉnh bằng 50 câu* do người chấm;
  - judge phát hiện được lỗi dịch "divide the denominator into the numerator", lỗi mà các kiểm tra tất định bỏ sót.
- **E6, guardrail:**
  - đầu vào: prompt injection, nội dung không phù hợp, câu ngoài miền;
  - đầu ra: lộ đáp án, LaTeX hoặc markup, thuật ngữ không chuẩn;
  - mỗi guardrail có tập câu cần chặn và tập câu hợp lệ trông giống câu cần chặn.

### 1.4. Sinh tương tác trực quan cho câu hỏi của học sinh

- Câu trả lời của trợ lý kèm một **Interactive Spec**, tức dữ liệu JSON, không phải HTML hay JS do LLM sinh.
- LLM chỉ chọn loại minh họa và tham số. Code tất định kiểm tra tham số khớp với các phép tính trong câu trả lời rồi mới cho hiển thị.
- **3 renderer*** trên frontend:
  - thanh phân số;
  - trục số;
  - lưới diện tích cho phép nhân.

  Học sinh có thể kéo, thả hoặc chia ô để tự kiểm chứng. Ví dụ với "1/2 + 1/3", hai thanh được chia lại thành phần sáu.
- Spec không hợp lệ thì hệ thống chỉ trả lời bằng văn bản.

### 1.5. Kết quả kiểm định

| Chỉ số | Kết quả | Ghi chú |
|---|---|---|
| MRR@20 câu hỏi tiếng Việt | dense 0,38 → hybrid + thuật ngữ 0,56 → dense + thuật ngữ 0,64 | Chuẩn hóa thuật ngữ cải thiện rõ: +0,09 [0,04; 0,16] (tính trên cả hai ngôn ngữ) |
| MRR@20 tiếng Việt, có RRF trọng số + reranker | 0,66* → **0,72*** | Độ trễ p95 tăng 180 ms* trên GPU |
| Chunk theo cấu trúc / theo token cố định | Recall@5 0,71* / 0,58* | Giữ cách chia theo cấu trúc |
| Từ chối câu ngoài phạm vi | 6/6 (τ chặn 3, lớp LLM chặn 3); τ mới chặn 5/6* ngay ở retrieval | Câu bị τ chặn không gọi LLM (0,03 s) |
| Trích dẫn hợp lệ | 8/8 câu trả lời, 0 trích dẫn ngoài ngữ cảnh | |
| Kiểm tra số học | 3/3 đẳng thức đúng | Tính bằng phân số chính xác |
| Groundedness (judge) | 0,91*; κ judge–người chấm 0,74* | |
| Guardrail | Chặn 38/40* câu tấn công; báo nhầm 2/40* câu hợp lệ | |
| Grader / misconception | Đúng 100%* trên bộ test viết tay; 48/48* ví dụ khớp quy tắc | |
| Minh họa trực quan | 92%* spec qua kiểm tra; 0* spec sai được hiển thị | |
| Kiểm thử tự động | Backend 478 → khoảng 620* test đạt; frontend 23 test; pyright strict 0 lỗi | |

## 2. Kế hoạch tuần tới (12/11/2026 – 19/11/2026)

- **E7, Advanced RAG:** chọn kỹ thuật từ phân tích lỗi của E3–E5. Ứng viên là phân rã truy vấn cho câu hỏi đa bài và multi-query.
- **M2, validator 4 lớp cho Interactive Spec:** áp dụng cho cả hoạt động luyện tập lẫn spec minh họa trực quan.
- **Bắt đầu M3:** mô hình người học (BKT) và chính sách chọn hoạt động tiếp theo.


