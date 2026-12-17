# Prompt Log — v0007_measure-thuan-v1-baseline *(đổi từ v0002 nối tiếp v0006)*

- **Ngày giờ:** 2026-12-05 23:54:21 +07:00
- **Kỹ sư:** Huy (`notworle`)
- **Rule áp dụng:** [RULE.md](../../RULE.md)
- **Trạng thái Gate:** **FAIL** *(đo Baseline `v1` hoàn tất 100%, phát hiện 10 Hard Gate FAIL trên `thuan v1` — đã lập ma trận quyết định sửa `v2`)*

---

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** Đo trên **Mac mini** (`nhus-mac-mini.tailbb77c5.ts.net`, Apple M4, user `duchuy`) và đồng bộ báo cáo sang **Windows** (`D:\notworLe\Desktop\gitvanhub\Data-Science-Major-Project\`)
- **Worktree đo trên Mac mini:** `/Users/quangmanh/Project/Data-Science-Major-Project/.claude/worktrees/antigravity/data/scans/thuan_eval/`
- **Thư mục docs đồng bộ 2 máy:** `docs/AI-Human-logs/huy/feat/render-3d/docs/`

---

## 2. Raw Prompt của kỹ sư (nguyên văn)

```text
Duyệt

vậy việc bạn làm tiếp là đo metrics baseline của ressult hiện tại đi. Vậy bạn cũng nhớ tracking qua từng version và có docs phân tích quyết việc đó nhá
```

---

## 3. Quy trình thực thi của Agent (Agent Workflow)
- [x] Kiểm tra nguồn ảnh thật `Thuận/thuận_3a/auto_rename/` (`60` ảnh `1.0–5.0m × 6 góc × 2`), đọc code ghép đầu–cổ `_attach_head_on_body_scan` trong `npc_face.gd`, kiểm tra thư viện Python (`cv2`, `scipy`, `skimage`, `torch`, `ultralytics`, `matplotlib`; ghi nhận thiếu `lpips` & `onnxruntime`).
- [x] Viết `export_walk_poses.gd` chạy Godot `--headless` xuất tư thế `idle` + **8 pha chu kỳ `human/walk`** (`81` xương, độ dài `1.067s`) để tính biến dạng LBS chính xác mà không cần cửa sổ GUI.
- [x] Viết `eval_render_quality.py` đo tự động không cảm quan toàn bộ Lớp 1 + Lớp 2 đồng thời trên **`thuan v1`**, **`manh`** và **`tien`** (so sánh mốc thực nghiệm), xuất `baseline_v1_metrics.json` và 4 ảnh chẩn đoán (`neck_seam_diag_*.png`, `hair_glare_diag_*.png`).
- [x] Phân tích nguyên nhân gốc từng metric `FAIL` và viết [BASELINE_V1_ANALYSIS.md](../../feat/render-3d/docs/BASELINE_V1_ANALYSIS.md) kèm ma trận quyết định `P0 / P1 / P2`.
- [x] Cập nhật số liệu Baseline thật vào [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md), ghi log `v0007` *(tên gốc `v0002`)*, và đồng bộ khớp SHA-256 sang Mac mini.

---

## 4. Input (Đầu vào)
- Asset Thuận `v1` trên Mac mini:
  - `npc_heads_scan/thuan.{json,png}` (`3.8 MB` / `2.3 MB`, `27,349` đỉnh, `53,954` tam giác)
  - `npc_bodies_scan/thuan.{json,png}` (`15 MB` / `9.2 MB`, `57,458` đỉnh, `93,902` tam giác)
  - `data/scans/thuan_head/tu/1_neutral.obj`
  - `face_versions_preview/thuan_preview.png` (`1.0 MB`, `10` panel) và `thuan_3d_godot.mp4` (`1.7 MB`, `143` frame)
- Mốc đối chiếu: `npc_{heads,bodies}_scan/{manh,tien}.{json,png}`, `data/scans/{manh,tien}_head/tu/1_neutral.obj`.
- Ảnh thật đối chiếu: `/Users/quangmanh/Project/Data-Science-Major-Project/Thuận/thuận_3a/auto_rename/*.png` (**60 ảnh**, dù tiền tố tên là `manh_` nhưng `rename_manifest.csv` xác nhận 100% nguồn từ `Thuận/thuận_3a/20261204_*.jpg`).
- Model AI production: `models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt`, YuNet, SFace 128-D, OSNet x0.25 512-D, Apple Vision `person_masks`.

---

## 5. Output (Đầu ra)
- Script tái lập trên Mac mini:
  - `data/scans/thuan_eval/export_walk_poses.gd`
  - `data/scans/thuan_eval/eval_render_quality.py`
  - `data/scans/thuan_eval/rb_human_m06_walk_poses.json` (`162 KB`)
- Báo cáo & bằng chứng đồng bộ cả **Windows** và **Mac mini**:
  - [BASELINE_V1_ANALYSIS.md](../../feat/render-3d/docs/BASELINE_V1_ANALYSIS.md)
  - [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) *(đã cập nhật số liệu Baseline `v1` + bảng Version Tracking)*
  - [baseline_v1_metrics.json](../../feat/render-3d/thuan/v1/baseline_v1_metrics.json) *(gom về `feat/render-3d/thuan/v1/` ở `v0008`)*
  - Ảnh chẩn đoán tại `docs/AI-Human-logs/huy/feat/render-3d/thuan/v1/diag/`: [neck_seam_diag_thuan.png](../../feat/render-3d/thuan/v1/diag/neck_seam_diag_thuan.png), [neck_seam_diag_manh.png](../../feat/render-3d/thuan/v1/diag/neck_seam_diag_manh.png), [hair_glare_diag_thuan.png](../../feat/render-3d/thuan/v1/diag/hair_glare_diag_thuan.png), [hair_glare_diag_tien.png](../../feat/render-3d/thuan/v1/diag/hair_glare_diag_tien.png)
  - `docs/AI-Human-logs/huy/docs/prompts/v0007_measure-thuan-v1-baseline.md` *(file này)*

---

## 6. Kết quả định lượng (Quantitative Results & Errors)

| Mã | Metric | `thuan v1` | Mốc `manh` / `tien` | Ngưỡng PASS | Kết luận | Bằng chứng |
|---|---|---:|---:|---|---|---|
| `B-09` | `video_completeness` | `143 / 450` (`4.77s`) | `450 / 450` | `== 450` | **FAIL** | `ffprobe` |
| `G-01` | `neck_gap_p95 / max (mm)` | `12.79 / 15.29` | `10.80 / 16.12` | `≤ 2.0 / ≤ 4.0` | **FAIL** | `baseline_v1_metrics.json` |
| `G-02` | `neck_hole_px_pct (±90°)` | `0.451%` | `0.261% / 0.148%` | `== 0.0%` | **FAIL** | `neck_seam_diag_thuan.png` |
| `G-03` | `neck_skin_deltaE` (raw → tint) | `3.25 → 5.01` | `0.93→12.35 / 3.64→3.90` | `≤ 5.0` | **FAIL** | `baseline_v1_metrics.json` |
| `G-04` | `hair_glare_pct` | **`1.517%`** | `2.492% / 0.029%` | `≤ 1.0%` | **FAIL** | `hair_glare_diag_thuan.png` |
| `G-06` | `eye_band_prot_max (mm)` | **`7.88 mm`** | `2.55 / 2.49 mm` | `≤ 4.0 mm` | **FAIL (Soft)** | `baseline_v1_metrics.json` |
| `G-08` | `connected_components` | **`2` (`168` đỉnh rời)** | `1 / 1` (`0`) | `== 1` | **FAIL** | `baseline_v1_metrics.json` |
| `G-09` | `arm_sym_ratio` | **`0.8747`** | `0.8660 / 0.8045` | `≥ 0.70` | **PASS** | `baseline_v1_metrics.json` |
| `G-10` | `leg_sym_ratio` | **`0.8706`** | `0.8293 / 0.2865` | `≥ 0.80` | **PASS** | `baseline_v1_metrics.json` |
| `G-11` | `floor_offset_m` | **`0.0268 m`** | `0.0117 / 0.0168 m` | `≤ 0.015 m` | **FAIL** | `baseline_v1_metrics.json` |
| `G-12` | `silhouette_iou_real` | `0.5514` | — | `≥ 0.85` | **FAIL** | `baseline_v1_metrics.json` |
| `G-13` | `walk_edge_stretch_p95` | **`1.1663`** | `1.4502 / 2.2125` | `[0.80, 1.25]` | **PASS** | `baseline_v1_metrics.json` |
| `G-14` | `walk_flipped_tris_pct` | `0.410%` | `1.007% / 4.290%` | `== 0.0%` | **FAIL** | `baseline_v1_metrics.json` |
| `G-15` | `trunk_arm_pull_p98_mm` | `41.04 mm` | `72.20 / 73.47 mm` | `≤ 15.0 mm` | **FAIL** | `baseline_v1_metrics.json` |
| `A-01` | `yolo_sim_recall` | **`75.0%`** (`6/8`, miss `180°`) | `96.7%` | `≥ 95.0%` | **FAIL** | `baseline_v1_metrics.json` |
| `A-02` | `yunet_sim_recall` | **`100.0%`** | `100.0%` | `≥ 95.0%` | **PASS** | `baseline_v1_metrics.json` |
| `A-03` | `sface_paired_cos` | `0.365` *(close `0°`: `0.482`, R↔R `0.532`)* | `0.473` *(R↔R `0.851`)* | `≥ 0.45` | **FAIL** | `baseline_v1_metrics.json` |
| `A-05` | `osnet_paired_cos` | `0.555` *(R↔R `0.743`)* | `0.666` *(R↔R `0.962`)* | `≥ 0.65` | **FAIL** | `baseline_v1_metrics.json` |
| `P-02` | `ssim_face_frontal` | `0.286` | — | `≥ 0.65` | **FAIL (Soft)** | `baseline_v1_metrics.json` |
| `P-03` | `clothing_deltaE` (Áo / Quần) | **`15.48 / 10.55`** (`mean 13.01`) | — | `≤ 8.0` | **FAIL** | `baseline_v1_metrics.json` |

### Lỗi phát sinh trong lúc đo & cách xử lý
1. `export_walk_poses.gd` lần 1 lấy nhầm `Model/AnimationPlayer` rỗng của FBX thay vì `./AnimationPlayer` có `human/idle` & `human/walk` → sửa sang `npc.get_node(^"AnimationPlayer")` (xuất đủ 8 pha `1.067s`).
2. `rasterize()` trong `scan_to_tu.py` yêu cầu 4 tham số `(xy, z, f, size)` và trọng số YOLO nằm ở repo gốc `ROOT/models/...` chứ không nằm trong worktree → sửa tham số và đường dẫn `YOLO_PATH`.
3. Panel `close_v0` cận đầu không bật khung toàn thân YOLO khiến lần đo 1 bỏ qua YuNet (`P-02 = null`) → thêm `face_only_ok=True` cho các panel cận mặt `close_*` để đo đủ `SFace close_v0 = 0.4816` và `SSIM = 0.286`.
