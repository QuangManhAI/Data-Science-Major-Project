# Prompt Log v0025 — `lam v8`: Khép Kín Lỗ Nách, Xóa Dải Xám Phẳng & Dáng Mạn Áo Thẳng Đứng 2 Bên **Lâm (`lam`)**

- **Thời gian:** 2026-12-11 (`22:25 → 22:52 +07:00`)
- **Phản hồi Kỹ sư từ `lam v7`:** *"bỏ qua việc cải thiện mắt"* + ảnh chụp khung đi bộ nhìn từ phía sau (`uploaded_media_1797002690915.jpg`) khoanh vàng **2 vùng trên mạn áo sau lưng**:
  1. **Bên trái (khung chữ nhật vàng):** Lỗ hở tối màu hình tam giác ngay dưới nách trái + dải dọc màu xám phẳng lạc tông chạy dọc sườn trái xuống gấu áo.
  2. **Bên phải (vạch dọc vàng):** Mép ngoài mạn áo phải lồi lõm, gồ dưới nách và lởm chởm răng cưa ở gấu áo thay vì rủ thẳng đứng gọn gàng.
- **Phạm vi & Anchor Lock:**
  - **Giữ nguyên 100%** toàn bộ phần đầu/mặt/mắt/tóc/cổ 4K `lam v7` (không đụng chỉnh mắt theo yêu cầu), mặt trước áo có logo, quần ống rộng cắt may thẳng mượt `lam v6`, tay 2 đoạn, tất đen & dép xám giữa chân.
  - **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/*`); script `build_lam_v8_clean_shirt_sides.py` chạy idempotent từ `backup_v1/`.
- **Chính sách đánh giá (theo yêu cầu Kỹ sư):** **Bỏ rule đánh giá tự động bằng metric** — toàn bộ số liệu trong [v8_reference_info.json](../../feat/render-3d/lam/v8/v8_reference_info.json) chỉ mang tính **tham khảo (`reference_only`)**; Kỹ sư (Huy) đánh giá trực tiếp trên video, ảnh preview và các dải frame đối chiếu.
- **Vị trí đầu ra (cùng cấp với `thuan/` & `lam/v1..v7/`):** [docs/AI-Human-logs/huy/feat/render-3d/lam/v8/](../../feat/render-3d/lam/v8/)
- **Tài liệu liên quan:** [v0024 (`lam v7`)](v0024_lam-v7-4k-lifelike-face-and-natural-hair.md) · [v0023 (`lam v6`)](v0023_lam-v6-smooth-side-shirt-and-tailored-culottes.md)

---

[STATUS: COMPLETED]

## 1. Xử lý Gốc 3 Lỗi Mạn Áo Sau Lưng (`lam v7 → lam v8`)

1. **Xóa vách cũ đâm ra lưng & bịt kín 100% lỗ hở dưới nách 2 bên:**
   - Gỡ bỏ hoàn toàn tấm vách phẳng cũ `_make_side_rib_wall` đặt ở `x = ±0.150 m` (vốn vừa hẹp hơn bề ngang áo `±0.194 m` để hở lỗ dưới nách trái, vừa có mép sau `z = -0.125` đâm xuyên ngược ra mặt lưng).
   - Thay bằng **vỏ sườn áo + vòm nách khép kín bám sát hình elip thân áo (`0.980 × torso_ellipse`, `y = 0.815..1.258 m`, góc `±54°` có vát mép lùi nhẹ `2%`, tự kiểm pháp tuyến hướng ngoài)** dùng chung đúng hàm trọng số xương sống (`Pelvis → Spine → Spine1 → Spine2` dưới `y = 1.195 m`, chỉ tách `UpperArm` từ `y >= 1.195 m, |x| > 0.192 m`) → **không hở lỗ dưới nách ngay cả khi vung tay đi bộ**.
2. **Dáng 2 mạn áo trái/phải thẳng đứng mượt & viền gấu ngang gọn (hết phình nách & răng cưa):**
   - Áp dụng nắn 2 chiều mượt (vừa đẩy chỗ lõm ra vừa kéo chỗ phình dưới nách vào, dải chuyển rộng `|x| ∈ [0.095, 0.165 m]`) ôm đúng dáng áo thun hộp rủ thẳng đứng `rx = 0.192..0.194 m`, cộng 10 vòng Taubin smooth.
   - Cắt sạch toàn bộ các tam giác răng cưa lòi dưới `y = 0.808 m`, cân phẳng gấu áo ở `y = 0.815 m` và bổ sung **vành lật gấu áo khép kín 360°** (`y = 0.815..0.844 m`) → viền gấu gọn phẳng từ mọi góc.
3. **Xóa hoàn toàn dải dọc xám sáng phẳng ở mạn trái (khớp màu mặt lưng ↔ mặt trước):**
   - Nguyên nhân dải xám phẳng ở `v7` là mẫu vân cũ có tông sáng lạnh `[110, 116, 115]` tương phản mạnh với mặt lưng tối ấm `[88, 88, 81]`.
   - Tạo mới mẫu vân acid-wash **`512×512` lọc thông cao (`r = 24 px`) chuyển màu theo chiều trục Z** từ đúng màu mặt lưng `[92, 92, 86]` (sau lưng) mượt dần sang `[108, 114, 113]` (trước ngực) — không tạo vệt nối màu ở lưng và không tạo vệt tối ngang giữa eo; đồng thời làm sạch vết bóng tối/lem da tay trên texture mạn sườn.

---

## 2. Sản phẩm Đầu ra `lam v8` (Đã đồng bộ Windows ↔ Mac mini, khớp SHA-256)

- **Ảnh đối chiếu ĐÚNG góc đi bộ nhìn từ phía sau (`f=380..445` qua thùng rác xanh-vàng, trùng ảnh bạn khoanh):** [lam_v8_back_walk_check.png](../../feat/render-3d/lam/v8/lam_v8_back_walk_check.png)
- **Ảnh preview Godot 10 góc độ phân giải cao (`2880×648`):** [lam_preview.png](../../feat/render-3d/lam/v8/lam_preview.png) (`2,789,707 B`, SHA-256 `bcd29955...c9c6ed`)
- **Video Godot hành lang bệnh viện (15s, 450f, 1280×720, 30fps, `yuv420p bt709`):** [lam_3d_godot.mp4](../../feat/render-3d/lam/v8/lam_3d_godot.mp4) (`9,886,931 B`, SHA-256 `1b166e20...a84e80e`)
- **Chuỗi 6 pha đi bộ mặt bên & đỉnh bước đi:**
  - [lam_v8_walk_6phases_godot.png](../../feat/render-3d/lam/v8/lam_v8_walk_6phases_godot.png) · [walk_peak.png](../../feat/render-3d/lam/v8/lossless/walk_peak.png)
- **5 lưới so sánh Real (`lam_3a`) vs Sim (`lam v8`) theo khoảng cách (6 góc/lưới):**
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/lam/v8/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/lam/v8/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/lam/v8/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/lam/v8/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/lam/v8/compare_real_vs_sim_5m.png)
- **Ảnh lossless RGBA + mask & metadata (`reference_only`):**
  - `16` ảnh trong [lossless/](../../feat/render-3d/lam/v8/lossless/) (gồm [idle_000.png](../../feat/render-3d/lam/v8/lossless/idle_000.png), [idle_p90.png](../../feat/render-3d/lam/v8/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/lam/v8/lossless/idle_m90.png), [neck_p90.png](../../feat/render-3d/lam/v8/lossless/neck_p90.png), [neck_m90.png](../../feat/render-3d/lam/v8/lossless/neck_m90.png))
  - [v8_reference_info.json](../../feat/render-3d/lam/v8/v8_reference_info.json) (`450/450` frames, `REC-01 MAE = 3.222`, `mask_continuity = 1` trên 4/4 góc — **chỉ tham khảo**)
  - [timeline.json](../../feat/render-3d/lam/v8/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/lam/v8/camera_matrix_per_frame.json)
