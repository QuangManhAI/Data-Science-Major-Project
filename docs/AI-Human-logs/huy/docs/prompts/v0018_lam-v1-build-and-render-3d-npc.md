# Prompt Log v0018 — `lam v1`: Xây dựng & Render NPC 3D Digital Twin **Lâm (`lam`)** theo Quy trình Thuận (`v7`)

- **Thời gian:** 2026-12-10 → 2026-12-11 (`14:37 → 09:14 +07:00`)
- **Phạm vi:** Riêng nhân vật **Lâm (`lam`)** — **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/*`). Dữ liệu nguồn `thu-video-3d/Lâm/` giữ hoàn toàn trên Mac mini, không kéo về máy Windows.
- **Chính sách đánh giá (theo yêu cầu Kỹ sư):** **Bỏ rule đánh giá tự động bằng metric** — toàn bộ thông số trong [v1_reference_info.json](../../feat/render-3d/lam/v1/v1_reference_info.json) chỉ mang tính **tham khảo (`reference_only`)**; việc đánh giá trực tiếp do **Kỹ sư (Huy)** thực hiện trên video, ảnh preview và 5 lưới so sánh Real vs Sim.
- **Vị trí đầu ra (cùng cấp với `thuan/`):** [docs/AI-Human-logs/huy/feat/render-3d/lam/v1/](../../feat/render-3d/lam/v1/)
- **Tài liệu tham chiếu:** [FLOW.md](../../feat/render-3d/docs/FLOW.md) · [v0016 (`thuan v7`)](v0016_thuan-v7-2seg-straight-arms-and-sleeves.md)

---

[STATUS: COMPLETED]

## 1. Tóm tắt Quy trình Xây dựng `lam v1` (3 Giai đoạn trên Mac mini M4)

1. **Stage 1 — Trích khung 4K & Mask Apple Vision:**
   - Đầu (`lam_1.mp4`, `--win 4`): `225` khung sắc nét `2160×3840`.
   - Thân (`lam_2a.mp4`, `--win 6`): `237` khung sắc nét `2160×3840` + `237/237` mask `person_masks`.
2. **Stage 2 — Apple Object Capture (`full`):**
   - `lam_head/posed.usdz` (`216 MB`): `224/225` poses hợp lệ (**99.6%**).
   - `lam_body/posed.usdz` (`194 MB`): `235/237` poses hợp lệ (**99.2%**).
3. **Stage 3 — Dựng Đầu 3D + Thân 3D + Rigging & Render Godot 4.7.2 Metal:**
   - **Đầu 3D (`npc_heads_scan/lam.{json,png}`):**
     - `A4 scan_to_tu`: độ khớp trung vị **0.06 mm**, p95 **0.47 mm**.
     - `A5 fix_eyes`: vá 2 lỗ mắt, dùng trực tiếp bản bake 8K sạch của Object Capture (`1_neutral_oc.jpg`), khử vệt chói trần xanh ở đỉnh tóc (`y > 78 mm`), xuất **không dùng `--keep-eyes`** để gắn **2 nhãn cầu 3D thật** (`verts=26,543`, `tris=52,172`, `eye_d=73.2 mm`, `Eyeball children=2`).
   - **Thân 3D (`npc_bodies_scan/lam.{json,png}` — `run_scan_body_lam_v1.py`, riêng cho Lâm):**
     - **Thích ứng đúng trang phục thật của Lâm:** áo thun cổ tròn xám acid-wash tay ngắn (`Y_HEM = 0.708 m`, `Y_SLV = 1.195 m`) + quần đen ống rộng (`culottes`) + dép EVA xám mờ không lỗ Crocs (`y_min = 0.000 m`, đồng bộ XZ theo gấu quần sau rig).
     - **Gỡ ghi đè áo đen gốc & khử ngược sáng buổi tối:** bỏ block tô áo đen của `reconstruct_gaps.py` trong bộ nhớ, nâng sáng/cân bằng màu mặt lưng áo bị tối ngược sáng buổi tối (`back [45,52,56]` → khớp mặt trước `[117,117,110]`), đồng thời phủ vân vải xám acid-wash lên vách hông CSG.
     - **Chia 2 ống quần cân 50/50 & cô lập chân L/R:** ghi đè `_find_leg_mid_x` về đúng trục đối xứng `x = 0.0` (`legL = 21,419` vs `legR = 21,256`), rasterize đủ 2 chiều UV `CCW + CW`, remap `1,749` đỉnh mặt trong bắp chân bị trùng đảo UV da sang ô vải quần đen riêng.
     - **Tay trần 2 đoạn thẳng chuẩn giải phẫu (`v7`):** `Vai → Khuỷu → Cổ tay` bám đúng trục xương Rocketbox, hạ đầu khớp vai `P_sh` ẩn sâu `4.5 cm` bên trong vai áo, lấy màu da ấm từ cổ/mặt Lâm (`[113, 122, 151]`), trọng số ống tay áo bám `92% UpperArm`.
     - **Khớp cổ:** shrink-wrap `1,015` đỉnh cổ thân lên vỏ cổ đầu + cầu nối 2 vòng (`+232 tris`) + cân RGB cổ ấm loại trừ màu môi hồng (`ratio = [0.995, 1.000, 0.963]`).

---

## 2. Sản phẩm Đầu ra `lam v1` (Đã đồng bộ Windows ↔ Mac mini)

- **Ảnh preview Godot 10 góc (IDLE + WALK + cận mặt):** [lam_preview.png](../../feat/render-3d/lam/v1/lam_preview.png) (`1,124,562 B`, SHA-256 `20846293...7f375728`)
- **Video Godot hành lang bệnh viện (15s, 450f, 1280×720, 30fps, `yuv420p bt709`):** [lam_3d_godot.mp4](../../feat/render-3d/lam/v1/lam_3d_godot.mp4) (`10,523,299 B`, SHA-256 `c35bf589...d9ab968f`)
- **5 lưới so sánh Real (`lam_3a`) vs Sim (`lam v1`) theo khoảng cách (6 góc/lưới):**
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/lam/v1/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/lam/v1/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/lam/v1/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/lam/v1/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/lam/v1/compare_real_vs_sim_5m.png)
- **Chuỗi 6 pha đi bộ trên Godot & ảnh chẩn đoán pre-Godot:**
  - [lam_v1_walk_6phases_godot.png](../../feat/render-3d/lam/v1/diag/lam_v1_walk_6phases_godot.png)
  - [lam_v1_posed_verify.png](../../feat/render-3d/lam/v1/diag/lam_v1_posed_verify.png) · [lam_v1_arm_zigzag_check.png](../../feat/render-3d/lam/v1/diag/lam_v1_arm_zigzag_check.png) · [lam_v1_neck_verify.png](../../feat/render-3d/lam/v1/diag/lam_v1_neck_verify.png)
- **Ảnh lossless RGBA + mask & metadata (`reference_only`):**
  - `16` ảnh trong [lossless/](../../feat/render-3d/lam/v1/lossless/) (gồm [walk_peak.png](../../feat/render-3d/lam/v1/lossless/walk_peak.png), [idle_000.png](../../feat/render-3d/lam/v1/lossless/idle_000.png), [idle_p90.png](../../feat/render-3d/lam/v1/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/lam/v1/lossless/idle_m90.png))
  - [v1_reference_info.json](../../feat/render-3d/lam/v1/v1_reference_info.json) (`450/450` frames, `REC-01 MAE = 3.645`, `mask_continuity = 1` trên 4/4 góc — **chỉ tham khảo**)
  - [timeline.json](../../feat/render-3d/lam/v1/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/lam/v1/camera_matrix_per_frame.json)

---

## 3. Ghi chú Quan sát Trực quan gửi Kỹ sư Đánh giá (`v1` → gợi ý nếu làm `v2`)

- **Điểm tốt:** Gương mặt, mắt 3D, tóc và nhận diện gương mặt Lâm rất giống ảnh thật; áo thun xám acid-wash có logo trắng sắc nét; 2 tay 2 đoạn thẳng tự nhiên không zíc-zắc; dép xám khớp đúng gấu quần khi đứng và đi bộ; silhouette liền 1 khối.
- **Điểm dễ thấy cần lưu ý khi Kỹ sư xem trực tiếp để quyết định có sửa `v2` hay không:**
  1. **Khe hở ngang nhỏ dưới nách (góc nghiêng `±90°`):** thấy một dải khe nền hành lang ngay dưới miệng tay áo khi tay vung.
  2. **Nếp gờ đen ngang hông (`y ≈ 0.71 m`) & khe nhỏ giữa đùi trên góc chính diện `0°`:** do bước cắt `Final 0mm safety drop` bỏ hơi sâu tam giác vùng đũng lên tới `y = 0.66 m` và còn 2 vạt nhỏ ở mép hông.
  3. **Bóng tối nhẹ dưới cằm (cận cảnh `lam_preview.png`):** vùng giao cổ đầu/thân có vệt đổ bóng tối dưới cằm và tỉ lệ đầu (`93.5 mm`) hơi to nhẹ so với vai.
