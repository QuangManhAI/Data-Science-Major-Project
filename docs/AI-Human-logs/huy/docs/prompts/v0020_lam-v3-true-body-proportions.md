# Prompt Log v0020 — `lam v3`: Hiệu chỉnh Đúng Kích thước & Tỉ lệ Thân **Lâm (`lam`)** (Giữ nguyên 100% Đầu–Mắt–Cổ `v2`)

- **Thời gian:** 2026-12-11 (`11:00 → 11:15 +07:00`)
- **Phản hồi Kỹ sư từ `lam v2`:** *"mặt đã tốt và khá hơn, nhưng body khá size gap — chỉ cần làm body cho đúng kích thước tỉ lệ"*
- **Phạm vi & Anchor Lock:**
  - **Giữ nguyên 100% đầu, mắt và cổ `lam v2`** (`head_xf = 70.50 mm`, `chin_y = 1.515 m`, nhãn cầu `r = 0.205` lùi `3.0 mm`, khớp cổ `y_cut_0 = 1.460 m, y_cut_slope = 0.0`, `180` điểm `neck_pts`).
  - **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/*`); script `build_lam_v3_proportions.py` chạy idempotent từ `backup_v1/`.
- **Chính sách đánh giá (theo yêu cầu Kỹ sư):** **Bỏ rule đánh giá tự động bằng metric** — toàn bộ số liệu trong [v3_reference_info.json](../../feat/render-3d/lam/v3/v3_reference_info.json) chỉ mang tính **tham khảo (`reference_only`)**; Kỹ sư (Huy) đánh giá trực tiếp trên video, ảnh preview và 5 lưới so sánh Real vs Sim.
- **Vị trí đầu ra (cùng cấp với `thuan/` & `lam/v1..v2/`):** [docs/AI-Human-logs/huy/feat/render-3d/lam/v3/](../../feat/render-3d/lam/v3/)
- **Tài liệu liên quan:** [v0019 (`lam v2`)](v0019_lam-v2-fix-head-scale-neck-eyes-body.md) · [v0018 (`lam v1`)](v0018_lam-v1-build-and-render-3d-npc.md)

---

[STATUS: COMPLETED]

## 1. Đo đạc Size Gap (`lam v2` vs Ảnh thật `Real 2m/3m`) & Sửa `lam v3`

Đo trực tiếp trên lưới thước pixel `Real d2.0` & `Real d3.0` (`v+0, v+90, v-90`) chuẩn hóa theo chiều cao `H = 1.765 m`:

| Hạng mục cơ thể | Ảnh thật Lâm (`Real 2m/3m`) | `lam v2` (bị size gap) | **`lam v3` (đã hiệu chỉnh)** |
|---|---:|---:|---:|
| Cao độ gấu áo (`y_hem`) | `0.82 – 0.84 m` | `0.708 m` (`-12 cm` quá thấp) | **`0.825 m`** |
| Cao độ gấu quần lửng (`y_ankle`) | `0.13 – 0.15 m` (lộ cổ chân tất đen) | `0.066 m` (chùm sát dép) | **`0.132 m`** (lộ tất đen trên dép) |
| Bề ngang thân áo (trừ tay) `W_x` | `35.0 – 36.0 cm` | `43.4 – 45.0 cm` (`+9 cm`) | **`35.8 – 37.5 cm`** |
| Bề dày trước–sau thân `D_z` | `25.5 – 28.5 cm` | `40.9 – 48.7 cm` (**phồng ~1.65×**) | **`25.9 – 28.0 cm`** |
| Bề dày vùng hông trên `D_z` | `29.5 – 31.0 cm` | `48.8 cm` (**phồng ~1.62×**) | **`26.4 cm`** |
| Bề ngang quần (đùi → gấu) `W_x` | `36.5 → 41.5 cm` (suông chữ A) | `45.9` (gờ hông) `→ 41.2 cm` | **`37.6 → 40.0 cm`** (suông sạch) |
| Bề dày quần ống rộng `D_z` | `26.0 – 30.0 cm` | `35.7 cm` | **`26.7 – 27.0 cm`** |
| Dép EVA xám `W × D` | `~30 × 27 cm` (chĩa về trước) | `39.2 × 36.9 cm` (lùi ra sau) | **`29.0 × 25.7 cm`** (`y_min = 0.000 m`) |

**Kỹ thuật thực hiện trong `build_lam_v3_proportions.py`:**
1. **Tách thành phần rời chính xác (`connected components`):** Giữ nguyên 2 cánh tay trần bám đúng trục xương Rocketbox (`UpperArm → Forearm → Hand`, giấu gọn chỏm cầu đầu vai vào trong tay áo) và 2 chiếc dép EVA tách riêng; chỉ biến dạng mượt trên vỏ quần áo (`77,104` đỉnh).
2. **Ánh xạ chiều cao đơn điệu `PchipInterpolator` (`y → y_new`):** Nâng gấu áo `0.708 → 0.825 m` và gấu quần lửng `0.066 → 0.132 m`, khóa cứng `0 mm` dịch chuyển từ tay áo (`1.195 m`) lên cổ áo (`1.430+ m`) để không động chạm mặt/cổ `v2`.
3. **Thu gọn bề dày `Z` & bề ngang `X` theo đường cong thực tế, bảo toàn tách chân L/R:** Thu `D_z` về `25.9–28.0 cm` cân trục theo xương `Spine/Pelvis/Thigh`; cân `W_x` từng chân độc lập theo bên trái/phải ban đầu (không đẩy đỉnh qua `x = 0`, xóa `6` tam giác cầu nối chéo chân + `51` tam giác mảnh dọc); bảo vệ khoảng hở tay áo (`min_r = 5.8 cm`) và vai dốc tự nhiên.
4. **Cổ chân tất đen + đồng bộ trọng số skin mới:** Căn giữa 2 dép EVA (`x = ±9.2 cm, z = [-9.5, +16.5] cm`), thêm 2 ống cổ chân tất đen (`y = 4.5..21.5 cm`, bám `Calf/Foot`) nối kín vào quần lửng khi bước đi; tính lại trọng số skin mượt theo `y_hem = 0.825 m` (**0% trọng số `Thigh`** truyền lên áo thun).

---

## 2. Sản phẩm Đầu ra `lam v3` (Đã đồng bộ Windows ↔ Mac mini, khớp SHA-256)

- **Ảnh preview Godot 10 góc (IDLE + WALK + cận mặt & 3/4):** [lam_preview.png](../../feat/render-3d/lam/v3/lam_preview.png) (`1,109,989 B`, SHA-256 `53c2dc70...82a89503`)
- **Video Godot hành lang bệnh viện (15s, 450f, 1280×720, 30fps, `yuv420p bt709`):** [lam_3d_godot.mp4](../../feat/render-3d/lam/v3/lam_3d_godot.mp4) (`10,304,899 B`, SHA-256 `e0e431ba...16262dd8`)
- **5 lưới so sánh Real (`lam_3a`) vs Sim (`lam v3`) theo khoảng cách (6 góc/lưới):**
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/lam/v3/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/lam/v3/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/lam/v3/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/lam/v3/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/lam/v3/compare_real_vs_sim_5m.png)
- **Chuỗi 6 pha đi bộ trên Godot:** [lam_v3_walk_6phases_godot.png](../../feat/render-3d/lam/v3/diag/lam_v3_walk_6phases_godot.png)
- **Ảnh lossless RGBA + cận cổ + mask & metadata (`reference_only`):**
  - `16` ảnh trong [lossless/](../../feat/render-3d/lam/v3/lossless/) (gồm đỉnh bước đi [walk_peak.png](../../feat/render-3d/lam/v3/lossless/walk_peak.png), cận cổ nghiêng [neck_p90.png](../../feat/render-3d/lam/v3/lossless/neck_p90.png), [neck_m90.png](../../feat/render-3d/lam/v3/lossless/neck_m90.png), [idle_000.png](../../feat/render-3d/lam/v3/lossless/idle_000.png), [idle_p90.png](../../feat/render-3d/lam/v3/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/lam/v3/lossless/idle_m90.png))
  - [v3_reference_info.json](../../feat/render-3d/lam/v3/v3_reference_info.json) (`450/450` frames, `REC-01 MAE = 3.195`, `mask_continuity = 1` trên 4/4 góc, diện tích silhouette `±90°` gọn giảm ~30% sát dáng thật — **chỉ tham khảo**)
  - [timeline.json](../../feat/render-3d/lam/v3/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/lam/v3/camera_matrix_per_frame.json)
