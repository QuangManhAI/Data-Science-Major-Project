---
name: note-question
description: >-
  Chắt lọc các câu hỏi–đáp thực tế trong quá trình học, làm lab, debug hoặc ôn
  vấn đáp/review thành file ghi chú Markdown ngắn gọn, chống wall of text, gắn
  dẫn chứng code/số liệu thật từ repo và đúc kết mục "Lưu ý dễ nhầm". Dùng khi
  người dùng yêu cầu ghi chú Q&A, lưu lại các thắc mắc vừa hỏi, cập nhật file
  QA notes, hoặc tổng hợp note ôn vấn đáp. Không dùng để viết báo cáo đầy đủ
  hay tài liệu kiến trúc toàn bộ dự án.
---

# Note Question — Ghi chú Hỏi–Đáp nhanh

Biến các câu hỏi thật thành file cố định `ROOT/docs/NOTE_QUESTIONS.md` **ngắn, dễ quét, nhớ lâu**, bám sát bằng chứng trong repo.
Xem mẫu chuẩn về cấu trúc, giọng văn và mật độ chữ tại [references/RL_QA_NOTES.md](./references/RL_QA_NOTES.md).

## Chế độ (tự chọn)
- **Tạo mới**: Chưa có `ROOT/docs/NOTE_QUESTIONS.md` → tạo mới tại đúng vị trí này (tự tạo thư mục `docs/` nếu chưa có).
- **Cập nhật**: Đã có `ROOT/docs/NOTE_QUESTIONS.md` → đọc trước, **giữ nguyên Q cũ**, nối `Q(n+1)...` và đồng bộ Header, TOC, `References`, `Lưu ý nhanh dễ nhầm`.

## Quy trình 4 bước

### 1. Gom & gộp câu hỏi
- Lọc các thắc mắc thật từ hội thoại (hoặc danh sách người dùng đưa).
- Gộp các câu hỏi gần ý thành 1 `Q` lớn (chia `### 1.`, `### 2.` bên trong nếu nhiều ý).
- Chỉ hỏi lại tối đa 1 câu nếu chưa rõ phạm vi câu hỏi cần ghi.

### 2. Xác minh bằng chứng trong repo
- Mở đọc thật mã nguồn, config, report, metrics, ảnh biểu đồ liên quan để lấy đúng **đường dẫn tương đối**, **tên hàm + số dòng (`#L...`)** và **số liệu thật**.
- Nếu là hỏi–đáp thuần lý thuyết (không có repo), bỏ qua phần dẫn link và mục `Which`.

### 3. Viết câu trả lời theo đúng dạng câu hỏi

| Dạng câu hỏi | Khung trình bày |
| :--- | :--- |
| **Đúng/Sai, hay nhầm, so sánh** | Chốt **Đúng / Chưa đúng / Tách 2 tầng** ngay dòng đầu → 2–4 gạch giải thích bản chất + dẫn chứng. |
| **Khái niệm / cơ chế** | **What / Why / When / Which** (link hàm & file) + **Kết luận 1 câu** bằng ví von sáng ý (nếu cần). |
| **Đọc bảng / nhiều biểu đồ** | Chia `### 1.`, `### 2.`…; mỗi bảng/hình 2–4 gạch chốt số liệu chính + ý nghĩa kỹ thuật. |
| **Nguyên nhân / cải tiến / trade-off** | Nguyên nhân gốc (2–3 gạch) → Rủi ro thực tế hoặc hướng cải tiến từ đơn giản đến nâng cao. |

### 4. Đúc kết bẫy & rà soát
- Với mỗi điểm dễ trả lời sai khi vấn đáp/review, thêm 1 mục vào cuối file (`## Lưu ý nhanh dễ nhầm`).
- Kiểm tra lại: link tương đối còn đúng đường dẫn, anchor trong TOC khớp tiêu đề, timestamp `Last Updated` đã cập nhật.

## Cấu trúc file đầu ra
1. **Header gọn**: ``# Ghi chú Hỏi–Đáp nhanh <Chủ đề> (`NOTE_QUESTIONS.md`)`` + metadata (`Motivation/Background`, `Purpose`, `Overview Pipeline`, `Detailed Plan`, `References`, `Created`, `Last Updated`, `[STATUS: ACTIVE]`). Nếu repo có convention Markdown riêng, ưu tiên theo convention của repo.
2. **`## Table of Contents`**: Anchor tới từng `Q1..Qn` và mục `Lưu ý nhanh dễ nhầm`.
3. **`## Q1.` … `## Qn.`**: Giữ đúng giọng câu hỏi thực tế của người học; dùng công thức ngắn (`$...$`) khi cần.
4. **`## Lưu ý nhanh dễ nhầm`** *(hoặc `... khi vấn đáp`)*: Danh sách đánh số, mỗi bẫy 1–2 câu, **in đậm** ý chốt ngay đầu dòng.

## Quy tắc chống Wall of Text
- **Chốt đáp án trước, giải thích sau**: dòng đầu của mỗi `Q` phải trả lời thẳng.
- **Không viết đoạn văn > 3 dòng**: chia thành bullet 1–2 câu, **in đậm** từ khóa/con số chính, dùng `code` cho biến/tham số.
- **Giọng tự nhiên, giữ thuật ngữ gốc**: viết như giải thích để người đọc hiểu ngay; giữ thuật ngữ tiếng Anh chuyên ngành.
- **Cắt bỏ mọi chú thích thừa**: không nhồi lý thuyết sách giáo khoa, không giải thích điều hiển nhiên.

## Không làm
- Không bịa số liệu, tên hàm, số dòng hay đường dẫn file chưa đọc.
- Không chép nguyên văn hội thoại dài hay dán khối code dài (chỉ dẫn link `#L...` hoặc biểu thức 1 dòng).
- Không ghi đè làm mất các `Q` cũ khi đang cập nhật file.
- Không biến ghi chú hỏi–đáp thành báo cáo dài khó đọc lướt.
