# Reports — 0001_find-real-human-npcs

- **Ngày hoàn tất:** 2026-12-03
- **Mục tiêu:** Tìm kiếm 10–15 NPC người thật (≥ 5 ảnh thật/ứng viên), lọc & đưa vào Godot benchmark đa góc/khoảng cách, đề xuất bộ chỉ số chọn lọc để giảm Sim-to-Real gap.

## Danh sách báo cáo chính (theo đường dẫn yêu cầu `docs/AI-Human-logs/huy/feat/use-exist-npc/`)

1. **[01_survey_real_npcs.md](../../../../feat/use-exist-npc/01_survey_real_npcs.md)** — Khảo sát 13 nguồn NPC người thật, hồ sơ 14 ứng viên HSRD-100 (10/10 cá nhân thật, CC BY 4.0), minh chứng 6 ảnh DSLR gốc/ứng viên, và mục **Ngoại lệ (Exceptions)**.
2. **[02_godot_benchmark_and_selection.md](../../../../feat/use-exist-npc/02_godot_benchmark_and_selection.md)** — Bộ 6 chỉ số chọn lọc (0–100), kết quả benchmark 270 frame trên Godot (`2–5m × 0–180°` + `0.9m` portrait) bằng 5 model (`SFace`, `OSNet x0.25`, `YuNet`, `YOLO26s COCO`, `Hospital YOLO v6`), bảng so sánh trực quan, gói chọn lọc 10–14 NPC, ví dụ hành động và checklist.

## Tóm tắt kết quả chính

- **Số lượng đạt chuẩn:** **14 ứng viên người thật** (bao phủ 10/10 cá nhân thật khác nhau, tuổi 21–64, 4 nhóm sắc tộc; mỗi ứng viên có 6 ảnh DSLR thật gốc + 1 GLB `LOD1` 4K JPEG PBR nặng 6.41–10.21 MB).
- **Điểm chọn lọc trung bình 14 NPC thật:** **91.8 / 100** (so với baseline Rocketbox `human_m06`: **58.2 / 100**).
- **Chứng minh giảm Sim-to-Real gap:** `SFace Real→Sim = 0.709` (gần sát trần ảnh thật–ảnh thật `0.711`), `OSNet Real→Sim = 0.796`, `YOLO26s COCO = 100% / 0.906`, `Hospital YOLO v6 = 98.7% / 0.762`.
- **3 Hard-case giá trị cho Fine-tune YOLO v6:** `HSR0023-Body-042` (áo polo sáng bị nhầm `doctor` 75%), `HSR0102-Body-043` (áo tím + tóc xù còn 88% / 0.48), `HSR0161-Body-006` (hoodie đen + mũ trượt góc sau 180° @ 2m).

## Bảng ảnh trực quan đã xuất (`docs/AI-Human-logs/huy/feat/use-exist-npc/images/`)

- `01_real_5photos_part1.jpg` & `01_real_5photos_part2.jpg` — Minh chứng ≥ 5 ảnh DSLR người thật.
- `02_compare_real_intro_godot_angles_part1.jpg` & `_part2.jpg` — So sánh Người thật | Studio Cover | Godot 0.9m | Godot 2m (`0°, 45°, 90°, 180°`).
- `03_compare_godot_distances_part1.jpg` & `_part2.jpg` — So sánh theo khoảng cách (`2m, 3m, 4m, 5m` @ `0°`).
- `04_selection_score_chart.png` — Biểu đồ xếp hạng 14 NPC thật vs baseline Rocketbox.
