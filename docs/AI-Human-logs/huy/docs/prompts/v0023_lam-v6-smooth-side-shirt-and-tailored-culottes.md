# Prompt Log v0023 — `lam v6`: Mạn Áo 2 Bên Mượt Đồng Vân & Quần Ống Rộng Cao Thẳng Đứng Mượt **Lâm (`lam`)**

- **Thời gian:** 2026-12-11 (`15:16 → 15:27 +07:00`)
- **Phản hồi Kỹ sư từ `lam v5`:** *"thứ nhất áo sau cái tay 2 bên bị 1 mảng lớn áo rách, làm áo trùng màu với phần áo khác, chỉnh nó mượt cho áo 2 bên mượt nhá; quần thì ở mông méo xẹo, quần nó phải cao thẳng đứng, đôi phần có nếp nhăn không cần quá phức tạp, làm sao nó mượt như ảnh"*
- **Phạm vi & Anchor Lock:**
  - **Giữ nguyên 100%** đầu–mắt–cổ `v2`, vai dốc mượt không viền đậm & form áo nới nhẹ `v4/v5`, tay 2 đoạn & dép xám tất đen.
  - **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/*`); script `build_lam_v6_smooth_shirt_and_culottes.py` chạy idempotent từ `backup_v1/`.
- **Chính sách đánh giá (theo yêu cầu Kỹ sư):** **Bỏ rule đánh giá tự động bằng metric** — toàn bộ số liệu trong [v6_reference_info.json](../../feat/render-3d/lam/v6/v6_reference_info.json) chỉ mang tính **tham khảo (`reference_only`)**; Kỹ sư (Huy) đánh giá trực tiếp trên video, ảnh preview và 5 lưới so sánh Real vs Sim.
- **Vị trí đầu ra (cùng cấp với `thuan/` & `lam/v1..v5/`):** [docs/AI-Human-logs/huy/feat/render-3d/lam/v6/](../../feat/render-3d/lam/v6/)
- **Tài liệu liên quan:** [v0022 (`lam v5`)](v0022_lam-v5-circled-fixes-and-looser-shirt.md) · [v0021 (`lam v4`)](v0021_lam-v4-smooth-shoulders-and-watertight-pants.md)

---

[STATUS: COMPLETED]

## 1. Xử lý Gốc 2 Vấn đề Chính (`lam v5 → lam v6`)

1. **Mạn áo 2 bên sau tay mượt & đồng vân acid-wash (hết rách & hết sọc dọc):**
   - Đẩy các đỉnh lõm ở mạn sườn áo (`y ∈ [0.805, 1.215 m], |x| > 0.115 m`) bung ra ngang mặt elip liền mạch với thân trước/sau, sau đó chạy **8 vòng Taubin smooth không co rút** (`λ = 0.40, μ = -0.41`) trên `22,667` đỉnh sườn áo & cầu vai để bề mặt 2 bên mịn đều, và cân bằng viền gấu áo ngang `y = 0.812 m`.
   - Tạo mẫu vân vải acid-wash **vuông 1:1 đẳng hướng `512×512`** ở vùng biên UV trống (`u > 0.88`, không chồng lên bất kỳ phần da/dép nào), cân đúng sắc mặt trước `[109.6, 115.2, 114.4]` và chiếu lại UV tỉ lệ 1:1 (`0.44m × 0.44m`) cho `23,974` tam giác sườn áo + vách nách → triệt tiêu hoàn toàn vệt sọc dọc và sự lệch màu/khối tối dưới tay.
2. **Quần ống rộng cao thẳng đứng, mượt, hết méo mông & hết lỗ:**
   - Thay thế toàn bộ `83,139` tam giác quần scan bị móp/méo/lủng ở vùng vải đen thiếu đặc trưng dưới `y = 0.808 m` bằng **quần ống rộng cắt may chuẩn tỉ lệ ảnh thật Lâm (`Real 2m/3m`)** (`8,209` đỉnh, `15,976` tam giác — giúp toàn bộ lưới thân nhẹ hơn gần 3×, xuống còn `50,269` đỉnh / `90,401` tam giác):
     - **Cạp–mông đối xứng tròn mượt (`y = 0.618..0.875 m`):** Mặt trước phẳng gọn, mặt sau bo cong nhẹ tự nhiên, đũng khép kín mượt và trùm sâu `+6.3 cm` vào trong gấu áo → **hết 100% lỗi méo mông**.
     - **2 ống quần cao thẳng đứng (`y = 0.132..0.782 m`):** Dáng suông thẳng chữ A nhẹ (`37 → 40 cm`), khe giữa gọn tự nhiên sát ảnh thật, rủ nếp sóng vải dọc thật nhẹ (`±3.6 mm`, mịn ở mông/hông), gấu lửng có nếp gấp lật vào trong `3.3 cm` + mặt lót trong tối màu, chất liệu vải than mờ `[35, 39, 44]` mịn đồng đều.
     - **Trọng số xương `Pelvis → L/R Thigh → L/R Calf` mượt** với vùng chuyển gối rộng `16 cm` quanh khớp gối Rocketbox (`y = 0.501 m`) → bước đi tự nhiên không gãy/méo gối.

---

## 2. Sản phẩm Đầu ra `lam v6` (Đã đồng bộ Windows ↔ Mac mini, khớp SHA-256)

- **Ảnh preview Godot 10 góc (IDLE + WALK + cận mặt & 3/4):** [lam_preview.png](../../feat/render-3d/lam/v6/lam_preview.png) (`1,099,647 B`, SHA-256 `b3693835...e70f3cd6`)
- **Video Godot hành lang bệnh viện (15s, 450f, 1280×720, 30fps, `yuv420p bt709`):** [lam_3d_godot.mp4](../../feat/render-3d/lam/v6/lam_3d_godot.mp4) (`9,972,648 B`, SHA-256 `cdd92eab...a1a675f8`)
- **Đỉnh bước đi & chuỗi 6 pha đi bộ:**
  - [walk_peak.png](../../feat/render-3d/lam/v6/lossless/walk_peak.png) · [lam_v6_walk_6phases_godot.png](../../feat/render-3d/lam/v6/diag/lam_v6_walk_6phases_godot.png)
- **5 lưới so sánh Real (`lam_3a`) vs Sim (`lam v6`) theo khoảng cách (6 góc/lưới):**
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/lam/v6/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/lam/v6/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/lam/v6/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/lam/v6/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/lam/v6/compare_real_vs_sim_5m.png)
- **Ảnh lossless RGBA + cận vai/cổ + mask & metadata (`reference_only`):**
  - `16` ảnh trong [lossless/](../../feat/render-3d/lam/v6/lossless/) (gồm [neck_p90.png](../../feat/render-3d/lam/v6/lossless/neck_p90.png), [neck_m90.png](../../feat/render-3d/lam/v6/lossless/neck_m90.png), [idle_000.png](../../feat/render-3d/lam/v6/lossless/idle_000.png), [idle_p90.png](../../feat/render-3d/lam/v6/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/lam/v6/lossless/idle_m90.png))
  - [v6_reference_info.json](../../feat/render-3d/lam/v6/v6_reference_info.json) (`450/450` frames, `REC-01 MAE = 3.011`, `mask_continuity = 1` trên 4/4 góc — **chỉ tham khảo**)
  - [timeline.json](../../feat/render-3d/lam/v6/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/lam/v6/camera_matrix_per_frame.json)
