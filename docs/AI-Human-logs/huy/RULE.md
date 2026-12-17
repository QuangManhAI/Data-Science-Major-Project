# RULE — Quy chuẩn Quản trị Prompt & Đánh giá Kỹ thuật (`huy`)

- **Phạm vi áp dụng:** Mọi phiên làm việc giữa kỹ sư **Huy (`notworle`)** và **AI Agent** trong dự án `Data-Science-Major-Project` (cả trên máy **Windows** và máy **Mac mini**).
- **Hiệu lực:** Chuẩn thống nhất cấp cao nhất dưới `docs/AI-Human-logs/huy/`. Các log cũ `0001..0005` đã gom về `docs/AI-Human-logs/huy/docs/prompts/` làm dữ liệu lịch sử; từ `v0006` trở đi, mọi prompt mới **bắt buộc** tuân thủ tài liệu này.

---

## 1. Quy chuẩn Tracking Prompt (`docs/AI-Human-logs/huy/docs/prompts/`)

Mọi phiên thực thi có sinh thay đổi (code, docs, model, benchmark, cấu hình) **bắt buộc** tạo 1 file log duy nhất theo quy ước đặt tên:

```text
docs/AI-Human-logs/huy/docs/prompts/<version>_<task_tom_tat>.md
```

- **`<version>`:** Đánh số tăng tuần tự 4 chữ số có tiền tố `v`: `v0001`, `v0002`, `v0003`... Không trùng lặp, không bỏ số.
- **`<task_tom_tat>`:** Chữ thường không dấu, nối bằng dấu gạch ngang `-`, dài 3–6 từ phản ánh đúng mục tiêu kỹ thuật (ví dụ: `v0006_render3d-flow-eval-rule-docs.md`, `v0007_measure-thuan-v1-baseline.md`).
- **Đồng bộ 2 máy:** Khi làm việc xuyên máy (Windows ↔ Mac mini), file log phải được đồng bộ khớp nội dung giữa hai môi trường (kiểm tra bằng SHA-256 hoặc `git`).

### Template bắt buộc cho mỗi file prompt log (đủ 6 mục)

```markdown
# Prompt Log — <version>_<task_tom_tat>

- **Ngày giờ:** YYYY-MM-DD HH:MM:SS +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** PASS | FAIL | BLOCKED | WAIVER

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Windows / Mac mini (`nhus-mac-mini.tailbb77c5.ts.net`) / Cả hai
- **Nhánh Git & Worktree:** `<branch>` · `<đường dẫn tuyệt đối thư mục làm việc>`

## 2. Raw Prompt của kỹ sư (nguyên văn)
```text
<dán nguyên văn 100% prompt kỹ sư, không tự ý biên tập>
```

## 3. Quy trình thực thi của Agent (Agent Workflow)
1. Xác nhận hiểu bài & hỏi lại các điểm mơ hồ (nếu có).
2. Checklist bước thực hiện (đánh dấu `[x]` / `[ ]`).
3. Các lệnh / thay đổi kỹ thuật đã thực thi.

## 4. Input (Đầu vào)
- Liệt kê đường dẫn chính xác, dung lượng, số lượng mẫu, phiên bản/commit của từng file/dataset đầu vào.

## 5. Output (Đầu ra)
- Liệt kê đường dẫn chính xác, dung lượng, số lượng file sinh ra hoặc chỉnh sửa.

## 6. Kết quả định lượng (Quantitative Results & Errors)
| Metric | Baseline (trước) | Giá trị mới (sau) | Ngưỡng PASS | Kết luận | Bằng chứng (file/log/ảnh) |
|---|---:|---:|---|---|---|
| ... | ... | ... | ... | PASS / FAIL | `path/to/evidence` |

- **Lỗi phát sinh & cách xử lý:** (ghi rõ mã lỗi, nguyên nhân gốc, cách sửa; nếu không có ghi `Không phát sinh lỗi`).
```

---

## 2. Tâm thế Kỹ sư & Quy tắc Cấm Cảm quan (Zero-Subjectivity Rule)

1. **Cấm tuyệt đối đánh giá bằng cảm quan** đối với **cả AI Agent lẫn Kỹ sư**:
   - Không được dùng các nhận định chủ quan như *"trông ổn"*, *"khá đẹp"*, *"xấu quá"*, *"tạm đạt"*, *"mượt rồi"* làm tiêu chuẩn duyệt `PASS` hoặc kết luận `FAIL`.
   - Mọi khẳng định chất lượng bắt buộc phải gắn đủ **4 thành phần**:
     `[Tên Metric] | [Giá trị đo thực tế] | [Ngưỡng chuẩn] | [Bằng chứng: log / JSON / ảnh đo]`.
2. **Quy tắc đo trước — sửa sau (Measure → Fix → Re-measure):**
   - Trước khi chỉnh sửa bất kỳ tham số hay thuật toán nào trên model 3D, bắt buộc có **bảng số liệu Baseline** của phiên bản trước.
   - Sau khi sửa, bắt buộc chạy đo lại trên **cùng bộ dữ liệu & cùng cấu hình** để chứng minh chênh lệch ($\Delta$) cải thiện và xác nhận không làm tụt (regression) các metric khác.
3. **Không sửa code dùng chung khi chưa kiểm chứng chéo:**
   - Khi tinh chỉnh riêng cho một đối tượng (ví dụ `thuan`), ưu tiên tạo wrapper/config tách biệt để không phá vỡ chất lượng của các đối tượng đã đạt chuẩn (`huy`, `manh`, `tien`, `ha`, `duc`).
4. **Quyền Phân tích & Báo lỗi Trực quan của Kỹ sư (Engineer Error-Analysis Right):**
   - Kỹ sư **có toàn quyền** mô tả lỗi, khoanh vùng khuyết tật, nêu cảm nhận trực quan hoặc so sánh đối chiếu với mẫu tham chiếu (ví dụ: *"bàn chân bị què/mất phom"*, *"góc ±90° chân mỏng"*, *"tay teo"*, *"mắt lé"*, *"kính cong dính má"*) trong giai đoạn **phân tích lỗi (Error Analysis / Bug Triage)** mà **không bị coi là vi phạm `G-01`**.
   - Khi kỹ sư nêu phân tích lỗi trực quan, Agent **bắt buộc tiếp nhận làm giả thuyết điều tra → kiểm chứng nguyên nhân gốc trên mesh/code thật → quy đổi thành metric định lượng & ngưỡng `PASS/FAIL`** trong `EVALUATION.md` trước khi sửa và nghiệm thu.
   - Quy tắc cấm cảm quan chỉ chặn việc **dùng nhận xét cảm tính để chốt `PASS/FAIL` kết quả cuối** hoặc **bỏ qua bước đo định lượng**.

---

## 3. Cơ chế Nhắc nhở & Chặn Vượt rào (Engineer & Agent Guardrail)

Agent **có trách nhiệm chủ động nhắc nhở và chặn chốt kết quả** nếu phát hiện kỹ sư (hoặc chính agent) vi phạm bất kỳ điều kiện nào sau đây:

| Mã vi phạm | Hành vi vi phạm | Hành động bắt buộc của Agent |
|---|---|---|
| **G-01** | Dùng nhận xét cảm quan (*"thấy đẹp/ổn rồi, chốt luôn"*) để **duyệt `PASS` / kết luận `FAIL` cuối cùng** thay cho metric định lượng *(KHÔNG áp dụng khi kỹ sư đang mô tả/phân tích lỗi trực quan theo Mục 2.4)* | Phát cảnh báo `[GUARDRAIL WARNING: G-01]`, yêu cầu đo & gắn metric cụ thể trong `EVALUATION.md` trước khi chốt trạng thái `PASS/FAIL` |
| **G-02** | Đề xuất bỏ qua bước đo metric hoặc chốt `PASS` khi vẫn còn **Hard Gate = FAIL** | Phát cảnh báo `[GUARDRAIL WARNING: G-02]`, **từ chối đánh dấu `PASS`**, liệt kê rõ từng metric chưa đạt ngưỡng |
| **G-03** | Tự ý hạ ngưỡng tiêu chuẩn `PASS` trong `EVALUATION.md` cho vừa với kết quả hiện tại mà không có cơ sở kỹ thuật | Phát cảnh báo `[GUARDRAIL WARNING: G-03]`, yêu cầu giữ nguyên ngưỡng gốc hoặc ghi lý do khoa học + cập nhật phiên bản tài liệu |
| **G-04** | Bỏ qua bước xác nhận làm rõ yêu cầu mơ hồ hoặc bỏ qua ghi prompt log vào `docs/prompts/` | Dừng lại, hỏi rõ yêu cầu + chốt checklist, và bổ sung đầy đủ file log theo đúng template Mục 1 |

### Mẫu cảnh báo chuẩn của Agent
```text
[GUARDRAIL WARNING: <G-01|G-02|G-03|G-04>]
- Phát hiện vi phạm: <mô tả ngắn gọn, khách quan>
- Metric / Gate chưa đạt: <tên metric | giá trị đo | ngưỡng chuẩn>
- Hành động yêu cầu: <chạy script đo / sửa lỗi cụ thể trước khi chốt PASS>
- Ngoại lệ (nếu kỹ sư cố ý vượt qua): cần xác nhận rõ "WAIVER + lý do kỹ thuật" để ghi vào prompt log.
```

---

## 4. Quy tắc Giao tiếp & Xác nhận Trước khi Thực thi

1. **Không hiểu phải hỏi lại ngay:** Nếu yêu cầu còn thiếu đường dẫn, phạm vi máy thực thi, định nghĩa metric, hoặc tiêu chuẩn đầu ra → tuyệt đối không tự suy diễn.
2. **Chốt hiểu bài → Checklist → Thực thi:** Với mọi task nhiều bước, agent phải tóm tắt ngắn những gì đã hiểu, trình bày checklist thực thi rõ ràng, nhận xác nhận của kỹ sư rồi mới chạy.
