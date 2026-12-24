# Prompt Log v0021 — `lam v4`: Vuốt Mượt Vai Trước–Sau & Vá Kín 100% Lỗ Quần Ống Rộng **Lâm (`lam`)**

- **Thời gian:** 2026-12-11 (`11:49 → 13:58 +07:00`)
- **Phản hồi Kỹ sư từ `lam v3`:** *"áo có cái vai bị chểnh lên trước sau; quần bị lủng lỗ"*
- **Phạm vi & Anchor Lock:**
  - **Giữ nguyên 100%** đầu–mắt–cổ `v2` (`head_xf = 70.50 mm`, `r_eye = 0.205` lùi `3.0 mm`, khớp cổ liền mạch `y_cut_0 = 1.460 m`) và tỉ lệ thân gọn đúng kích thước thật của `v3` (`y_hem = 0.825 m`, `y_ankle = 0.132 m`, `W_x = 36–40 cm`, `D_z = 26–28 cm`).
  - **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/*`); script `build_lam_v4_shoulders_pants.py` chạy idempotent từ `backup_v1/`.
- **Chính sách đánh giá (theo yêu cầu Kỹ sư):** **Bỏ rule đánh giá tự động bằng metric** — toàn bộ thông số trong [v4_reference_info.json](../../feat/render-3d/lam/v4/v4_reference_info.json) chỉ mang tính **tham khảo (`reference_only`)**; Kỹ sư (Huy) đánh giá trực tiếp trên video, ảnh preview, cận vai/cổ và 5 lưới so sánh Real vs Sim.
- **Vị trí đầu ra (cùng cấp với `thuan/` & `lam/v1..v3/`):** [docs/AI-Human-logs/huy/feat/render-3d/lam/v4/](../../feat/render-3d/lam/v4/)
- **Tài liệu liên quan:** [v0020 (`lam v3`)](v0020_lam-v3-true-body-proportions.md) · [v0019 (`lam v2`)](v0019_lam-v2-fix-head-scale-neck-eyes-body.md)

---

[STATUS: COMPLETED]

## 1. Nguyên nhân Gốc & Sửa Phẫu thuật `lam v3 → lam v4`

1. **Sửa lỗi "áo có cái vai bị chểnh lên trước sau":**
   - **Nguyên nhân:** Ở `v3`, `lock_neck` ngắt nén bề dày `Z` từ `y = 1.36 m` trên toàn bộ bề ngang vai, khiến vùng lưng trên–ngực trên (`y = 1.38..1.44 m`) phình ngược ra `D_z = 24.9 cm` (`z = -17.1..+7.8 cm`) đồng thời sống vai giữ ngang cao `1.42 m` ra tận `|x| = 24 cm`.
   - **Sửa `v4`:**
     - Vuốt nén bề dày `Z` đơn điệu liên tục từ ngực trên thẳng vào cổ áo (`25.5 cm @ 1.24 m → 22.4 cm @ 1.32 m → 19.2 cm @ 1.38 m → 16.8 cm @ 1.425 m → 14.6 cm @ 1.455 m`, khớp khít bán kính cổ `_neck_radii` nên không tạo gờ cổ).
     - Áp dốc vai tự nhiên hướng xuống (`dy = -3.8 cm` từ gốc cổ `|x| = 9.5 cm` ra đầu vai `|x| = 22 cm`), thu gọn bề dày mũ vai quanh mặt phẳng cánh tay (`max_sh_rz = 7.5 cm`), và giấu sâu `834` đỉnh chỏm trên tay trần vào trong tay áo (`y_max = 1.324 m`) để không bao giờ đâm xuyên trước/sau/đỉnh vai.
2. **Sửa lỗi "quần bị lủng lỗ":**
   - **Nguyên nhân:** Lưới quần ống rộng gốc từ scan có `3,120` cạnh biên hở (các khoảng trống lớn `30–69 cm` mặt trong đùi/bắp chân, lỗ ống quyển trước `19 cm`, khe ngang hông `28 cm`), kết hợp back-face culling 1 mặt và `1,592` đỉnh texture quần mang màu sáng/be của nền sàn gây cảm giác thủng lỗ.
   - **Sửa `v4` (bọc kín 4 lớp đồng bộ xương):**
     - **Lớp 1 — 2 ống lót quần kín toàn chiều cao (`y = 0.136..0.818 m`):** Đo mặt cắt từng ống chân L/R theo `28` lát cắt sau biến dạng, đặt lùi vào trong `4.5 mm` với trọng số skin `Pelvis → Thigh → Calf` giống hệt vỏ quần ngoài → bịt kín 100% mọi lỗ hở ở cả đứng yên lẫn đi bộ.
     - **Lớp 2 — Lõi hông/đũng mở rộng (`y = 0.660..0.880 m`, bám `Pelvis`):** Trùm cao `+5.5 cm` lên phía trên gấu áo `0.825 m`, xóa dứt khe ngang hông `28 cm`.
     - **Lớp 3 — Lót mặt trong vải tối 2 chiều (`+83,047 tris`, lùi `-1.5 mm` theo pháp tuyến):** Triệt tiêu hoàn toàn hiện tượng xuyên sáng do back-face culling ở mọi góc nhìn thấp/nghiêng.
     - **Lớp 4 — Làm sạch texture quần cô lập (`975,802` texel ố sáng/be):** Khử toàn bộ mảng màu sàn sáng trên vùng UV quần đen (tách biệt tuyệt đối khỏi áo và da), đưa về sắc vải than mờ `[30, 34, 38]` giữ nguyên nếp gấp tự nhiên.

---

## 2. Sản phẩm Đầu ra `lam v4` (Đã đồng bộ Windows ↔ Mac mini, khớp SHA-256)

- **Ảnh preview Godot 10 góc (IDLE + WALK + cận mặt & 3/4):** [lam_preview.png](../../feat/render-3d/lam/v4/lam_preview.png) (`1,107,056 B`, SHA-256 `b8ba1cf9...6ed40cbe`)
- **Video Godot hành lang bệnh viện (15s, 450f, 1280×720, 30fps, `yuv420p bt709`):** [lam_3d_godot.mp4](../../feat/render-3d/lam/v4/lam_3d_godot.mp4) (`10,227,207 B`, SHA-256 `4af09a5e...1d8fc298`)
- **5 lưới so sánh Real (`lam_3a`) vs Sim (`lam v4`) theo khoảng cách (6 góc/lưới):**
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/lam/v4/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/lam/v4/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/lam/v4/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/lam/v4/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/lam/v4/compare_real_vs_sim_5m.png)
- **Chuỗi 6 pha đi bộ trên Godot:** [lam_v4_walk_6phases_godot.png](../../feat/render-3d/lam/v4/diag/lam_v4_walk_6phases_godot.png)
- **Ảnh lossless RGBA + cận vai/cổ + mask & metadata (`reference_only`):**
  - `16` ảnh trong [lossless/](../../feat/render-3d/lam/v4/lossless/) (gồm cận vai/cổ nghiêng [neck_p90.png](../../feat/render-3d/lam/v4/lossless/neck_p90.png), [neck_m90.png](../../feat/render-3d/lam/v4/lossless/neck_m90.png), đỉnh bước đi [walk_peak.png](../../feat/render-3d/lam/v4/lossless/walk_peak.png), [idle_000.png](../../feat/render-3d/lam/v4/lossless/idle_000.png), [idle_p90.png](../../feat/render-3d/lam/v4/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/lam/v4/lossless/idle_m90.png))
  - [v4_reference_info.json](../../feat/render-3d/lam/v4/v4_reference_info.json) (`450/450` frames, `REC-01 MAE = 3.183`, `mask_continuity = 1` trên 4/4 góc — **chỉ tham khảo**)
  - [timeline.json](../../feat/render-3d/lam/v4/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/lam/v4/camera_matrix_per_frame.json)
