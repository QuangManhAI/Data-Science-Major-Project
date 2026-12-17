# Prompt Log — v0008_reorg-sync-thuan-v1-results

- **Ngày giờ:** 2026-12-06 01:02:00 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** **PASS** *(hoàn tất đồng bộ kết quả nhẹ `thuan v1` vào `feat/render-3d/thuan/v1/`, sửa `100%` link Markdown hỏng sau khi đổi thư mục, đạt `0` broken links và khớp `100%` SHA-256 giữa Windows & Mac mini)*

---

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Đồng bộ cả **Windows** và **Mac mini** (`nhus-mac-mini.tailbb77c5.ts.net`, user `duchuy`)
- **Đường dẫn Windows (nhánh `feat/custom-npc`):** `D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\docs\AI-Human-logs\huy\`
- **Đường dẫn Mac mini (nhánh `feat/rl-v3-engagement`):** `/Users/quangmanh/Project/Data-Science-Major-Project/docs/AI-Human-logs/huy/`

---

## 2. Raw Prompt của kỹ sư (nguyên văn)

```text
hay bạn đồng bộ result vô local đi D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\docs\AI-Human-logs\huy\feat\render-3d\thuan
tui có đổi vị trí nên docs đính link tới sẽ sai, bạn sửa giúp
cách nào ok nhỉ?
```

---

## 3. Quy trình thực thi của Agent (Agent Workflow)
- [x] Khảo sát cấu trúc thư mục mới trên Windows sau khi kỹ sư di chuyển `feat/custom-npc/render-3d/` → `feat/render-3d/`, gom `prompts/0001..0005` vào `docs/prompts/` và đổi `v0001` → `v0006`.
- [x] Đồng bộ toàn bộ **12 file kết quả nhẹ** của Thuận `v1` (`10.45 MB` / `9.97 MiB`) vào `docs/AI-Human-logs/huy/feat/render-3d/thuan/v1/` (tách rõ thư mục gốc kết quả + `diag/` + `ref/`), xóa bản trùng `feat/render-3d/docs/baseline_v1/` và đổi `v0002` → `v0007` nối tiếp `v0006`.
- [x] Quét tự động toàn bộ `*.md` dưới `docs/AI-Human-logs/huy/`, phát hiện và sửa toàn bộ `27` link tương đối bị gãy + đường dẫn văn bản cũ trong `RULE.md`, `FLOW.md`, `EVALUATION.md`, `BASELINE_V1_ANALYSIS.md`, `0001..0005`, `v0006`, `v0007`, `01_survey_real_npcs.md`.
- [x] Chạy lại bộ kiểm tra link tự động xác nhận **`0` link hỏng**.
- [x] Ghi prompt log `v0008_reorg-sync-thuan-v1-results.md` theo đúng 6 mục chuẩn `RULE.md`.
- [x] Đồng bộ cấu trúc mới sang Mac mini (`/Users/quangmanh/Project/Data-Science-Major-Project/docs/AI-Human-logs/huy/`), dọn thư mục/file cũ (`feat/custom-npc/render-3d`, `v0001`, `v0002`) và xác minh SHA-256 khớp `100%` giữa 2 máy.

---

## 4. Input (Đầu vào)
- Kết quả nhẹ `thuan v1` từ Mac mini (worktree `.claude/worktrees/antigravity`) & bản lưu cục bộ trước đó:
  - `face_versions_preview/{thuan_preview.png,thuan_3d_godot.mp4,manh_preview.png,tien_preview.png}`
  - `data/scans/thuan_head/tu/views.png` (`thuan_head_views.png`), `data/scans/thuan_body/{carve_check.png,body_check.png}`
  - `data/scans/thuan_eval/{baseline_v1_metrics.json,neck_seam_diag_thuan.png,neck_seam_diag_manh.png,hair_glare_diag_thuan.png,hair_glare_diag_tien.png}`
- Không đồng bộ các file raw nặng (`Thuận_1.mp4` `91.6 MB`, `Thuận_2.mp4` `113.8 MB`, `posed.usdz`, `frames/`, `npc_bodies_scan/thuan.{json,png}`) vào `docs/` để tránh phình repo Git.
- Toàn bộ tài liệu Markdown dưới `docs/AI-Human-logs/huy/` (`26` file trước khi thêm `v0008`).

---

## 5. Output (Đầu ra)
- Thư mục kết quả theo phiên bản (mở trực tiếp tại máy Windows, không cần HTTP server):
  - [thuan_preview.png](../../feat/render-3d/thuan/v1/thuan_preview.png) (`1,080,212 B`)
  - [thuan_3d_godot.mp4](../../feat/render-3d/thuan/v1/thuan_3d_godot.mp4) (`1,749,799 B`)
  - [baseline_v1_metrics.json](../../feat/render-3d/thuan/v1/baseline_v1_metrics.json) (`13,551 B`)
  - `diag/` (`7` ảnh chẩn đoán, `2,529,259 B`): [thuan_head_views.png](../../feat/render-3d/thuan/v1/diag/thuan_head_views.png), [carve_check.png](../../feat/render-3d/thuan/v1/diag/carve_check.png), [body_check.png](../../feat/render-3d/thuan/v1/diag/body_check.png), [neck_seam_diag_thuan.png](../../feat/render-3d/thuan/v1/diag/neck_seam_diag_thuan.png), [neck_seam_diag_manh.png](../../feat/render-3d/thuan/v1/diag/neck_seam_diag_manh.png), [hair_glare_diag_thuan.png](../../feat/render-3d/thuan/v1/diag/hair_glare_diag_thuan.png), [hair_glare_diag_tien.png](../../feat/render-3d/thuan/v1/diag/hair_glare_diag_tien.png)
  - `ref/` (`2` mẫu mốc đối chiếu): [manh_preview.png](../../feat/render-3d/thuan/v1/ref/manh_preview.png), [huy.mp4](../../feat/render-3d/thuan/v1/ref/huy.mp4) *(kỹ sư đã thay `tien_preview.png` bằng `huy.mp4` sau `v0008`)*
- Tài liệu đã cập nhật link & đường dẫn mới:
  - [RULE.md](../../RULE.md)
  - [FLOW.md](../../feat/render-3d/docs/FLOW.md) · [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) · [BASELINE_V1_ANALYSIS.md](../../feat/render-3d/docs/BASELINE_V1_ANALYSIS.md)
  - [v0006_render3d-flow-eval-rule-docs.md](./v0006_render3d-flow-eval-rule-docs.md) · [v0007_measure-thuan-v1-baseline.md](./v0007_measure-thuan-v1-baseline.md) · `v0008_reorg-sync-thuan-v1-results.md` *(file này)*
  - Các báo cáo lịch sử `0001..0005` và [01_survey_real_npcs.md](../../feat/use-exist-npc/01_survey_real_npcs.md)

---

## 6. Kết quả định lượng (Quantitative Results & Errors)

| Metric | Trước (`v0007` sau đổi folder) | Sau (`v0008`) | Ngưỡng PASS | Kết luận | Bằng chứng |
|---|---:|---:|---|---|---|
| Số link Markdown tương đối bị gãy (`docs/AI-Human-logs/huy/**/*.md`) | `27` *(trên `26` file)* | **`0`** *(trên `27` file, `90` link kiểm tra)* | `== 0` | **PASS** | Script `check_md_links.py` |
| Số file kết quả nhẹ `thuan v1` tại `feat/render-3d/thuan/v1/` | `0` | **`12`** (`10,452,039 B` ≈ `9.97 MiB`) | `== 12` & `< 20 MiB` | **PASS** | Inventory `feat/render-3d/thuan/v1/` |
| Số file raw nặng (`> 20 MB`) bị đẩy nhầm vào `docs/` | `0` | **`0`** | `== 0` | **PASS** | `check_md_links.py` |
| Sai khác SHA-256 giữa Windows và Mac mini (bộ `render-3d/` + `RULE.md` + `v0006..v0008`) | Lệch cấu trúc cũ/mới | **`0 / 19` file lệch** | `== 0` | **PASS** | Kiểm tra `sha256` chéo 2 máy |

- **Lỗi phát sinh & cách xử lý:** Không phát sinh lỗi.
