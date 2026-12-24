# Prompt Log v0024 — `lam v7`: Nâng Cấp Khuôn Mặt 4K Sắc Nét Giống Ảnh Thật & Dáng Tóc Tự Nhiên **Lâm (`lam`)**

- **Thời gian:** 2026-12-11 (`15:38 → 15:58 +07:00`)
- **Phản hồi Kỹ sư từ `lam v6`:** *"mặt không giống như ảnh real, bạn cải thiện, ráng cho nó rõ hơn"*
- **Phạm vi & Anchor Lock:**
  - **Giữ nguyên 100%** toàn bộ thân thể `lam v6`: áo thun acid-wash mạn sườn mượt 1:1 không sọc, vai dốc tự nhiên không viền đậm, quần ống rộng cao thẳng đứng mượt không méo mông/không lỗ, tay 2 đoạn, tất đen & dép xám giữa chân (kèm cắt gọn nhẹ vết gấu áo lởm chởm dưới `y = 0.812 m`).
  - **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/*`); script `build_lam_v7_lifelike_face.py` chạy idempotent từ `backup_v1/` + texture 4K gốc `lam_head/tu/1_neutral_oc.jpg`.
- **Chính sách đánh giá (theo yêu cầu Kỹ sư):** **Bỏ rule đánh giá tự động bằng metric** — toàn bộ số liệu trong [v7_reference_info.json](../../feat/render-3d/lam/v7/v7_reference_info.json) chỉ mang tính **tham khảo (`reference_only`)**; Kỹ sư (Huy) đánh giá trực tiếp trên video, ảnh preview và 5 lưới so sánh Real vs Sim.
- **Vị trí đầu ra (cùng cấp với `thuan/` & `lam/v1..v6/`):** [docs/AI-Human-logs/huy/feat/render-3d/lam/v7/](../../feat/render-3d/lam/v7/)
- **Tài liệu liên quan:** [v0023 (`lam v6`)](v0023_lam-v6-smooth-side-shirt-and-tailored-culottes.md) · [v0022 (`lam v5`)](v0022_lam-v5-circled-fixes-and-looser-shirt.md)

---

[STATUS: COMPLETED]

## 1. Xử lý Gốc Độ Giống & Độ Rõ Nét Khuôn Mặt (`lam v6 → lam v7`)

1. **Nâng cấp texture đầu lên 4K gốc `4096×4096` (gấp 4× điểm ảnh so với `2048×2048` ở `v1..v6`) + khử mờ đa tỉ lệ:**
   - Xuất trực tiếp từ ảnh Object Capture 4K gốc `lam_head/tu/1_neutral_oc.jpg` (khớp UV 1:1 không bóng ma) sang `npc_heads_scan/lam.png` (`4096×4096`).
   - Áp dụng **Unsharp Mask đa tỉ lệ chỉ trên kênh sáng** (`r = 2.5 px` + `r = 12 px`, giữ nguyên sắc da không tạo viền màu) và **nướng đổ bóng hốc 3D hình học (`crevice AO [0.80, 1.03]`)** trực tiếp từ `26,543` đỉnh mặt → làm rõ sống mũi, cánh mũi, nếp mí, gò má, khóe miệng và vành tai rõ nét hơn hẳn.
2. **Xóa khối "mũ nồi đen" +5.8 cm trên đỉnh đầu → vòm tóc tròn tự nhiên có vân sợi:**
   - Trong `v1..v6`, khối nhiễu bầu trời `y_loc ∈ [1.72, 2.535]` bị tô đen bệt như đội mũ nồi cao làm sai lệch hẳn nhận diện khuôn mặt Lâm.
   - Đã điêu khắc vòm sọ tóc tròn 3D theo tâm đầu thực (`cx = +0.06, cz = -1.28`), hạ đỉnh `y_loc_max: 2.535 → 1.887` (`crown_y: 1.765 m → 1.748 m`), kéo gọn phần gồ sau gáy (`back_z_min = -2.714`) + 6 vòng Taubin smooth vùng đỉnh tóc và thay vùng lóa trời bằng **vân sợi tóc đen-nâu than tự nhiên** lấy mẫu từ chính tóc 4K của Lâm (không tô đen bệt).
3. **Bù ánh sáng cháy trắng của Godot (`BACKLIGHT = 0.32`) & cân chỉnh đường nét chuẩn Lâm thật:**
   - Hạ nhẹ độ cháy sáng vùng má/mũi (`gain = 0.86`, `gamma = 1.13`) đưa sắc da má về tông ấm tự nhiên `[190.0, 160.8, 147.7]` khớp ảnh thật `Real 4K` / `Real 1m`, không bị lóa trắng phẳng dưới đèn trần bệnh viện.
   - Cân đối lại độ lệch quai hàm trái/phải của bản scan (`-5.5%` bên phình / `+2.5%` bên lõm + độ đầy bầu mặt `+3%`, `scale = 71.50 mm`), làm đậm rõ cặp chân mày thẳng đặc trưng, giữ mắt hạnh nhân gọn tự nhiên (`eye_radius = 0.194`, thụt `-3.2 mm`, viền mi trên thanh mảnh), dịu bớt độ hồng chói ở môi (`sat × 0.72`) và làm mượt sạch hoàn toàn vùng da cổ–xương đòn tiếp giáp cổ áo thun.

---

## 2. Sản phẩm Đầu ra `lam v7` (Đã đồng bộ Windows ↔ Mac mini, khớp SHA-256)

- **Ảnh preview Godot 10 góc độ phân giải cao (IDLE + WALK + cận mặt & 3/4, `2880×648`):** [lam_preview.png](../../feat/render-3d/lam/v7/lam_preview.png) (`2,791,758 B`, SHA-256 `17a8342a...34abd781`)
- **Video Godot hành lang bệnh viện (15s, 450f, 1280×720, 30fps, `yuv420p bt709`):** [lam_3d_godot.mp4](../../feat/render-3d/lam/v7/lam_3d_godot.mp4) (`9,942,142 B`, SHA-256 `d9098665...5513cc4`)
- **Đỉnh bước đi & chuỗi 6 pha đi bộ:**
  - [walk_peak.png](../../feat/render-3d/lam/v7/lossless/walk_peak.png) · [lam_v7_walk_6phases_godot.png](../../feat/render-3d/lam/v7/lam_v7_walk_6phases_godot.png)
- **5 lưới so sánh Real (`lam_3a`) vs Sim (`lam v7`) theo khoảng cách (6 góc/lưới):**
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/lam/v7/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/lam/v7/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/lam/v7/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/lam/v7/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/lam/v7/compare_real_vs_sim_5m.png)
- **Ảnh lossless RGBA + cận mặt/cổ + mask & metadata (`reference_only`):**
  - `16` ảnh trong [lossless/](../../feat/render-3d/lam/v7/lossless/) (gồm [idle_000.png](../../feat/render-3d/lam/v7/lossless/idle_000.png) có khung PiP cận mặt rõ nét, [neck_p90.png](../../feat/render-3d/lam/v7/lossless/neck_p90.png), [neck_m90.png](../../feat/render-3d/lam/v7/lossless/neck_m90.png), [idle_p90.png](../../feat/render-3d/lam/v7/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/lam/v7/lossless/idle_m90.png))
  - [v7_reference_info.json](../../feat/render-3d/lam/v7/v7_reference_info.json) (`450/450` frames, `REC-01 MAE = 3.022`, `mask_continuity = 1` trên 4/4 góc — **chỉ tham khảo**)
  - [timeline.json](../../feat/render-3d/lam/v7/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/lam/v7/camera_matrix_per_frame.json)
