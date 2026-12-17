# Prompt Log — v0006_render3d-flow-eval-rule-docs *(đổi từ v0001 nối tiếp 0001..0005)*

- **Ngày giờ:** 2026-12-05 23:27:12 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** PASS (hoàn tất bước tài liệu hóa & chuẩn hóa metric; chờ kỹ sư duyệt trước khi chạy script đo baseline & sửa model Thuận)

---

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Đồng bộ cả **Windows** và **Mac mini** (`nhus-mac-mini.tailbb77c5.ts.net`, user `duchuy`)
- **Đường dẫn Windows (nhánh `feat/custom-npc`):** `D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\docs\AI-Human-logs\huy\`
- **Đường dẫn Mac mini (nhánh `feat/rl-v3-engagement`):** `/Users/quangmanh/Project/Data-Science-Major-Project/docs/AI-Human-logs/huy/`

---

## 2. Raw Prompt của kỹ sư (nguyên văn)

```text
tạm thời chúng tôi vẫn dùn realvnc. 

Bối cảnh: tôi cần sửa output npc của bạn generate, cải thiện sát với thực tế, tốt
Yêu cầu
- Bạn viết docs ngắn gọn cái quy trình vô docs/Ai-human-duchuy@Nhus-Mac-mini AI-Human-logs % ls
Manh.md         Tuan.md         Uyen.md         Vuong.md        huy
duchuy@Nhus-Mac-mini AI-Human-logs % vô folder huy/feat/custom-npc/render-3d/docs/FLOW.md
- Và viết docs cách đánh giá, metric ghi docs [bộ phân tích metric Lớp 1 & Lớp 2 + 4 cách báo lỗi từ lượt trước] vô tương tự FLOW.md nhưng tên EVALUATION.md
ràng buộc:
- không hieur thì hỏi lại,
- làm với tâm thế kỹ sư, có số liệu, cách đánh giá, rõ, không dung cảm quan robot hay kỹ sư dùng cảm quan. Nhăc nếu kỹ sư vượt qua
Bonus yêu cầu:
- ở folder huy/RULE.md viết cái RULE.md tracking mọi prompt, prompt chứa ở docs/prompts/<version>_<task_tom_task>.md rồi nói làm việc thư mục nào, kỹ sư prompt gì, rồi quy tình của agent, rồi input ở dâu, ouptu ở dâu, kết quả

Và phải chốt là bạn hiểu chưa? rồi -> checklist
```

### Xác nhận 3 điểm chốt với kỹ sư trước khi thực thi
1. **Máy lưu file:** Đồng bộ cả Mac mini (`/Users/quangmanh/.../docs/AI-Human-logs/huy/`) lẫn Windows (`D:\notworLe\...\docs\AI-Human-logs\huy\`).
2. **Đường dẫn `docs/prompts/`:** Gom chung dưới `huy` tại `docs/AI-Human-logs/huy/docs/prompts/<version>_<task_tom_tat>.md`.
3. **Phạm vi lượt này:** Hoàn thiện 3 file docs (`RULE.md`, `FLOW.md`, `EVALUATION.md`) + log prompt `v0001` để kỹ sư duyệt trước khi viết script đo baseline & sửa model Thuận.

---

## 3. Quy trình thực thi của Agent (Agent Workflow)
- [x] Kiểm tra thực tế thư mục `docs/AI-Human-logs/huy/` trên cả Windows và Mac mini.
- [x] Chốt hiểu bài, hỏi lại 3 điểm mơ hồ (máy lưu, đường dẫn prompts, phạm vi) và trình checklist trước khi tạo file.
- [x] Viết `docs/AI-Human-logs/huy/RULE.md` (chuẩn tracking 6 mục bắt buộc + cơ chế Anti-Subjectivity Guard nhắc nhở kỹ sư `G-01..G-04`).
- [x] Viết `docs/AI-Human-logs/huy/feat/render-3d/docs/FLOW.md` *(ban đầu đặt ở `feat/custom-npc/render-3d/docs/`, đã chuyển sang `feat/render-3d/docs/` ở `v0008`)* (quy trình 3 chặng A/B/C + điều kiện RealVNC + bảng Input/Output/Gate + vòng lặp cải thiện).
- [x] Viết `docs/AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md` (100% định lượng: Lớp 1 `B-01..B-09`, `A-01..A-06` + Lớp 2 `G-01..G-15`, `P-01..P-03` thay hoàn toàn cảm quan + Release Gate).
- [x] Ghi nhận log prompt `v0006_render3d-flow-eval-rule-docs.md` *(tên gốc `v0001`)* đúng chuẩn `RULE.md`.
- [x] Đồng bộ toàn bộ 4 file sang Mac mini và đối chiếu kiểm tra SHA-256 khớp 100% giữa 2 máy.

---

## 4. Input (Đầu vào)
- Pipeline thực tế trên Mac mini: `/Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/sim_vision/python/identity/scan/*` và `sim_vision/godot/tools/{export_rb_pose.gd,preview_body.gd,record_twin_video.gd,inspect_body.gd,capture_benchmark.gd}`.
- Benchmark mẫu trên Mac mini: `/Users/quangmanh/Project/Data-Science-Major-Project/face_versions_preview/manh_sim2real_benchmark.md`.
- Log build baseline Thuận (`v1`) & ảnh kiểm chứng tại [0004_render-thuan-3d-digital-twin](./0004_render-thuan-3d-digital-twin/reports/README.md).
- Báo cáo benchmark 6 trụ cột trên Windows: `docs/AI-Human-logs/huy/feat/use-exist-npc/02_godot_benchmark_and_selection.md`.

---

## 5. Output (Đầu ra)
4 file tạo mới, đồng bộ giống nhau 100% trên cả Windows (`D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\`) và Mac mini (`/Users/quangmanh/Project/Data-Science-Major-Project/`):
1. `docs/AI-Human-logs/huy/RULE.md` — [RULE.md](../../RULE.md)
2. `docs/AI-Human-logs/huy/feat/render-3d/docs/FLOW.md` — [FLOW.md](../../feat/render-3d/docs/FLOW.md)
3. `docs/AI-Human-logs/huy/feat/render-3d/docs/EVALUATION.md` — [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md)
4. `docs/AI-Human-logs/huy/docs/prompts/v0006_render3d-flow-eval-rule-docs.md` *(file này)*

---

## 6. Kết quả định lượng (Quantitative Results & Errors)

| Tiêu chí kiểm chứng | Giá trị đo | Ngưỡng PASS | Kết luận | Bằng chứng |
|---|---:|---|---|---|
| Số file tài liệu bắt buộc tạo đủ | `4 / 4` | `== 4` | **PASS** | Danh sách Output Mục 5 |
| Số mục bắt buộc theo `RULE.md` trong log `v0006` | `6 / 6` | `== 6` | **PASS** | Mục 1–6 trong file này |
| Tổng số metric định lượng đã định nghĩa trong `EVALUATION.md` | `33` metric (`9` Build + `6` AI + `15` Geometry/Rig + `3` Perceptual) | `≥ 20` & `0` tiêu chí cảm quan | **PASS** | [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) |
| Số quy tắc Guardrail chống cảm quan & nhắc kỹ sư | `4` mã (`G-01..G-04`) | `≥ 3` | **PASS** | [RULE.md](../../RULE.md) |
| Sai khác SHA-256 giữa Windows và Mac mini | `0 / 4` file lệch *(xác minh ngay bước sync)* | `== 0` | **PASS** | Bước kiểm tra `Get-FileHash` vs `shasum -a 256` |

- **Lỗi phát sinh & cách xử lý:** Không phát sinh lỗi.
