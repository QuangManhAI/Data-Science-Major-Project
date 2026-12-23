# Prompt Log v0022 — `lam v5`: Sửa Đủ 5 Vùng Khoanh Tròn & Nới Nhẹ Form Áo **Lâm (`lam`)**

- **Thời gian:** 2026-12-11 (`14:54 → 15:05 +07:00`)
- **Phản hồi Kỹ sư từ `lam v4`:** *"tui có khoanh tròn lỗi, sửa vùng đó, và cái vai áo không cần có viền đậm như v đâu, áo nó to 1 tí 1 tí thui nhas"* — ảnh khoanh tròn: [Screenshot 2026-12-11 145121.png](../../feat/render-3d/lam/v4/error/Screenshot%202026-12-11%20145121.png)
- **Phạm vi & Anchor Lock:**
  - **Giữ nguyên 100%** đầu–mắt–cổ `v2`, dáng quần gọn & vai dốc mượt `v3/v4`.
  - **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/*`); script `build_lam_v5_circled_fixes.py` chạy idempotent từ `backup_v1/`.
- **Chính sách đánh giá (theo yêu cầu Kỹ sư):** **Bỏ rule đánh giá tự động bằng metric** — toàn bộ số liệu trong [v5_reference_info.json](../../feat/render-3d/lam/v5/v5_reference_info.json) chỉ mang tính **tham khảo (`reference_only`)**; Kỹ sư (Huy) đánh giá trực tiếp trên video, ảnh preview và 5 lưới so sánh Real vs Sim.
- **Vị trí đầu ra (cùng cấp với `thuan/` & `lam/v1..v4/`):** [docs/AI-Human-logs/huy/feat/render-3d/lam/v5/](../../feat/render-3d/lam/v5/)
- **Tài liệu liên quan:** [v0021 (`lam v4`)](v0021_lam-v4-smooth-shoulders-and-watertight-pants.md) · [v0020 (`lam v3`)](v0020_lam-v3-true-body-proportions.md)

---

[STATUS: COMPLETED]

## 1. Chi tiết Sửa 5 Vùng Khoanh Tròn + Nới Áo (`lam v4 → lam v5`)

1. **Khoanh tròn #1 (Viền cổ áo):** Làm gọn mép chuyển xám–da ở vòng cổ tròn phía trước (`y = 1.395..1.458 m`) và cân đều vùng da xương quai xanh về đúng tông da cổ ấm `target_neck_rgb`.
2. **Khoanh tròn #2 & #3 (Viền đậm 2 cầu vai — *"vai áo không cần có viền đậm như v đâu"*):**
   - Khử đường bóng nâu/tối in trên texture 2 cầu vai & đầu tay áo (`1,099,278` texel được làm dịu sáng đều về sắc vải xám acid-wash `[116, 121, 120]`, bảo vệ tuyệt đối da tay và cổ).
   - Chạy **4 vòng Taubin smooth không co rút** (`λ = 0.35, μ = -0.36`) trên `4,146` đỉnh vùng vai–tay áo để pháp tuyến chuyển mượt không còn gờ đổ bóng đậm.
3. **Khoanh tròn #4 (Mảng xám phẳng hông áo + khối tối dưới nách):**
   - Lấy mẫu vân vải **acid-wash thật** cân đúng độ sáng mặt trước áo (`mean RGB = [108.5, 115.0, 114.8], std ≈ 17` — bỏ giảm sáng tối nâu `0.82×` cũ).
   - Tách đỉnh ranh giới & chiếu lại UV phẳng `(z, y)` cho **`15,518` tam giác** mảng xám phẳng CSG ở mạn hông áo cùng vách nách lên đúng mẫu vân vải acid-wash thật → thân áo liền vân từ ngực qua hông, nách ra lưng.
4. **Khoanh tròn #5 (Dải sọc đen dọc mặt trước quần khi bước đi):**
   - Khớp màu ống lót kín, lớp lót mặt trong và bước làm sạch vệt ố về **đúng tông xám than mát `[42, 48, 54]`** của vải quần scan thật (thay vì đen bết `[30, 34, 38]` ở `v4`).
   - Đẩy lùi ống lót 2 chân sâu hơn (`-1.4 cm` sau nếp vải trước/sau) và thu gọn mặt trước lõi hông (`rz_top = 8.8 cm`) để ống lót không bao giờ lồi ra trước mặt quần khi đứng hay đi bộ mà vẫn bịt kín 100% lỗ hở.
5. **Nới nhẹ form áo (*"áo nó to 1 tí 1 tí thui nhas"*):**
   - Tăng nhẹ form áo khoảng `+6–7%`: bề ngang thân áo `36–37 cm → 38.8–39.8 cm`, bề dày `25.5–27.5 cm → 27.4–29.4 cm`, độ mở tay áo `54 → 56.2 cm`, hạ nhẹ gấu áo `0.825 → 0.810 m` rủ tự nhiên qua cạp quần.

---

## 2. Sản phẩm Đầu ra `lam v5` (Đã đồng bộ Windows ↔ Mac mini, khớp SHA-256)

- **Ảnh preview Godot 10 góc (IDLE + WALK + cận mặt & 3/4):** [lam_preview.png](../../feat/render-3d/lam/v5/lam_preview.png) (`1,109,833 B`, SHA-256 `70ef8dae...be3a17e8`)
- **Video Godot hành lang bệnh viện (15s, 450f, 1280×720, 30fps, `yuv420p bt709`):** [lam_3d_godot.mp4](../../feat/render-3d/lam/v5/lam_3d_godot.mp4) (`10,290,238 B`, SHA-256 `e54f34b9...308c753c`)
- **Đỉnh bước đi & chuỗi 6 pha đi bộ (trùng góc ảnh khoanh tròn):**
  - [walk_peak.png](../../feat/render-3d/lam/v5/lossless/walk_peak.png) · [lam_v5_walk_6phases_godot.png](../../feat/render-3d/lam/v5/diag/lam_v5_walk_6phases_godot.png)
- **5 lưới so sánh Real (`lam_3a`) vs Sim (`lam v5`) theo khoảng cách (6 góc/lưới):**
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/lam/v5/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/lam/v5/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/lam/v5/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/lam/v5/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/lam/v5/compare_real_vs_sim_5m.png)
- **Ảnh lossless RGBA + cận vai/cổ + mask & metadata (`reference_only`):**
  - `16` ảnh trong [lossless/](../../feat/render-3d/lam/v5/lossless/) (gồm [neck_p90.png](../../feat/render-3d/lam/v5/lossless/neck_p90.png), [neck_m90.png](../../feat/render-3d/lam/v5/lossless/neck_m90.png), [idle_000.png](../../feat/render-3d/lam/v5/lossless/idle_000.png), [idle_p90.png](../../feat/render-3d/lam/v5/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/lam/v5/lossless/idle_m90.png))
  - [v5_reference_info.json](../../feat/render-3d/lam/v5/v5_reference_info.json) (`450/450` frames, `REC-01 MAE = 3.186`, `mask_continuity = 1` trên 4/4 góc — **chỉ tham khảo**)
  - [timeline.json](../../feat/render-3d/lam/v5/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/lam/v5/camera_matrix_per_frame.json)
