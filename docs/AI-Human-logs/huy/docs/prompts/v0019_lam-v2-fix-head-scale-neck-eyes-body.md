# Prompt Log v0019 — `lam v2`: Sửa Tỉ lệ Đầu, Khớp Cổ Trơn, Mắt Có Hồn Không Lòi & Hoàn thiện Thân **Lâm (`lam`)**

- **Thời gian:** 2026-12-11 (`09:52 → 10:22 +07:00`)
- **Phản hồi Kỹ sư từ `lam v1`:** *"Quả đầu cơ bản to quá, chưa khớp với cổ, mắt chưa có hồn đang bị lòi mắt — sửa các chi tiết tui đã bảo trên"* (cùng các chi tiết thân đã ghi chú ở `v1`).
- **Phạm vi:** Riêng nhân vật **Lâm (`lam`)** — **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/*`), script chạy idempotent từ bản backup sạch `backup_v1/` (`build_lam_v2_surgical.py`).
- **Chính sách đánh giá (theo yêu cầu Kỹ sư):** **Bỏ rule đánh giá tự động bằng metric** — toàn bộ thông số trong [v2_reference_info.json](../../feat/render-3d/lam/v2/v2_reference_info.json) chỉ mang tính **tham khảo (`reference_only`)**; việc đánh giá trực tiếp do **Kỹ sư (Huy)** thực hiện trên video, ảnh preview, ảnh cận cổ/mắt và 5 lưới so sánh Real vs Sim.
- **Vị trí đầu ra (cùng cấp với `thuan/` & `lam/v1/`):** [docs/AI-Human-logs/huy/feat/render-3d/lam/v2/](../../feat/render-3d/lam/v2/)
- **Tài liệu liên quan:** [v0018 (`lam v1`)](v0018_lam-v1-build-and-render-3d-npc.md) · [FLOW.md](../../feat/render-3d/docs/FLOW.md)

---

[STATUS: COMPLETED]

## 1. Nguyên nhân Gốc & Sửa Phẫu thuật `lam v1 → lam v2`

1. **Sửa tỉ lệ đầu ("Quả đầu cơ bản to quá"):**
   - **Nguyên nhân:** `head_xf` của `v1` bị giữ ở tỉ lệ `93.51 mm` (bề rộng đầu gồm tóc mái `26.12 cm`, tỉ lệ đầu/vai ~`0.51` gây cảm giác đầu to).
   - **Sửa `v2`:** Thu tỉ lệ đầu về chuẩn giải phẫu **`70.50 mm`** (bề rộng đầu `19.69 cm`, tương đương chuẩn Thuận `70.62 mm` và ảnh thật `Real 2m/3m`), đặt cao độ cằm tự nhiên `chin_y = 1.515 m` (`crown_y = 1.765 m`) và căn đồng tâm cổ đầu – cổ áo tới `0.1 mm` (`neck_cx = +0.0132, neck_z0 = -0.0394`).
2. **Khớp cổ trơn không gờ ("chưa khớp với cổ"):**
   - **Nguyên nhân:** Trong `v1`, cổ thân mang trụ cằm/cổ cũ của tỉ lệ `93.5 mm` (`r ≈ 9.9 cm` lên tới `y = 1.56 m`), còn `npc_face.gd::_attach_head_on_body_scan()` cắt cổ đầu theo `y_cut_0` cao hơn + nghiêng (`y_cut_slope`) và uốn theo `29` điểm `neck_pts` lệch một bên — gây vệt tối dưới cằm và gờ bậc thang trên cổ.
   - **Sửa `v2`:**
     - Xóa dứt điểm **`2,210` tam giác** phần cuống cổ/cằm cũ nhô cao trên `lam_body` (`y > 1.468 m`, `r < 0.165 m`).
     - Đặt `y_cut_0 = 1.460 m`, `y_cut_slope = 0.0` và tạo **`180` điểm `neck_pts`** hình phễu 360° mượt từ trụ cổ (`rx = 5.9 cm, rz = 5.4 cm`) loe dần vào viền cổ áo thun (`rx = 9.0 cm, rz = 8.2 cm`) — toàn bộ phần cổ trần từ cằm xuống sát viền cổ áo là **một vỏ đầu liền mạch duy nhất**, dải mờ alpha `1.9 cm` (`y = 1.438..1.457 m`) ẩn hoàn toàn trong viền cổ áo.
     - Khử bóng nâu tối dưới cằm & cổ 360° trên cả `lam.png` lẫn `lam_body.png` theo mẫu da má ấm thật (`[226, 195, 179]` → da cổ `[210.2, 179.4, 161.1]`, bảo vệ tuyệt đối tóc đen), đồng bộ pháp tuyến cổ.
3. **Mắt có hồn, hết lòi mắt ("mắt chưa có hồn đang bị lòi mắt"):**
   - **Nguyên nhân:** Ở `v1`, nhãn cầu nhỏ (`r = 0.164`) và đặt nhô ra trước quá sát/vượt viền mí (`z` lồi), tạo cảm giác mắt trố và thiếu viền mí sâu.
   - **Sửa `v2`:** Căn tâm cả 2 nhãn cầu vào đúng tâm khe mí, tăng bán kính `eye_radius: 0.164 → 0.205` (tròng nâu đậm đầy tự nhiên chạm nhẹ mí trên), đẩy lùi tâm nhãn cầu sâu vào hốc mắt (`z = -0.2456 / -0.2563` → giác mạc lùi sâu **3.0 mm** sau viền mí, hết 100% lỗi lòi mắt kể cả góc nghiêng 90°), uốn nhẹ mép mí vào trong `1.3 mm` và tô chuyển sắc bóng lông mi trên ấm nhẹ trên `lam.png`.
4. **Hoàn thiện thân (bịt hở nách `±90°`, đáy đũng & lọc dải mảnh giữa ống quần):**
   - Bổ sung 2 vách lót hông dưới nách (`x = ±15.5 cm`, `y = 1.10..1.235 m`, thu gọn góc trước dưới ngực nên không lộ ngực ở góc 3/4), lấy **mẫu vân vải áo xám acid-wash thật** từ lưng áo (`score = 0.00`, giảm sáng `0.82×` tạo bóng hốc nách tự nhiên) → bịt kín 100% khe cửa xanh dưới nách ở cả `+90°` lẫn `-90°`.
   - Thêm lõi hông/đũng đen gọn (`y = 0.56..0.765 m`, bám `Pelvis`), làm mượt `2,002` đỉnh gồ mép hông ngoài và xóa `39` tam giác mảnh dọc giữa 2 ống quần.

---

## 2. Sản phẩm Đầu ra `lam v2` (Đã đồng bộ Windows ↔ Mac mini, khớp SHA-256)

- **Ảnh preview Godot 10 góc (IDLE + WALK + cận mặt & 3/4):** [lam_preview.png](../../feat/render-3d/lam/v2/lam_preview.png) (`1,117,268 B`, SHA-256 `44845d3b...07385f0a`)
- **Video Godot hành lang bệnh viện (15s, 450f, 1280×720, 30fps, `yuv420p bt709`):** [lam_3d_godot.mp4](../../feat/render-3d/lam/v2/lam_3d_godot.mp4) (`10,404,382 B`, SHA-256 `2e5441b8...06c3c16a`)
- **5 lưới so sánh Real (`lam_3a`) vs Sim (`lam v2`) theo khoảng cách (6 góc/lưới):**
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/lam/v2/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/lam/v2/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/lam/v2/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/lam/v2/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/lam/v2/compare_real_vs_sim_5m.png)
- **Chuỗi 6 pha đi bộ trên Godot:** [lam_v2_walk_6phases_godot.png](../../feat/render-3d/lam/v2/diag/lam_v2_walk_6phases_godot.png)
- **Ảnh lossless RGBA + cận cổ + mask & metadata (`reference_only`):**
  - `16` ảnh trong [lossless/](../../feat/render-3d/lam/v2/lossless/) (gồm cận cổ nghiêng [neck_p90.png](../../feat/render-3d/lam/v2/lossless/neck_p90.png), [neck_m90.png](../../feat/render-3d/lam/v2/lossless/neck_m90.png), đỉnh bước đi [walk_peak.png](../../feat/render-3d/lam/v2/lossless/walk_peak.png), [idle_000.png](../../feat/render-3d/lam/v2/lossless/idle_000.png), [idle_p90.png](../../feat/render-3d/lam/v2/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/lam/v2/lossless/idle_m90.png))
  - [v2_reference_info.json](../../feat/render-3d/lam/v2/v2_reference_info.json) (`450/450` frames, `REC-01 MAE = 3.454`, `mask_continuity = 1` trên 4/4 góc — **chỉ tham khảo**)
  - [timeline.json](../../feat/render-3d/lam/v2/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/lam/v2/camera_matrix_per_frame.json)

---

## 3. Quan sát Trực quan gửi Kỹ sư Đánh giá (`v2`)

- **Đã xử lý rõ rệt theo yêu cầu:**
  1. **Tỉ lệ đầu (`70.50 mm`)** cân đối tự nhiên với vai ở tất cả 6 góc (`1m–5m`), sát ảnh thật `Real 2m/3m`.
  2. **Khớp cổ (`lam_preview.png` & `lossless/neck_p90.png`)** liền mạch từ dưới cằm thẳng xuống cổ áo thun, không còn gờ ngang, không còn bóng tối nâu bết dưới cằm.
  3. **Đôi mắt** có chiều sâu và thần thái tự nhiên, nằm gọn trong mí (hết lòi mắt ở cả chính diện, 3/4 lẫn góc nghiêng 90°).
  4. **Khe cửa xanh dưới nách ở `±90°`** đã được bịt kín 100%, ngực áo logo trắng sạch ở góc 3/4.
- **Chi tiết nhỏ còn từ lưới scan thân gốc (nếu Kỹ sư muốn cải thiện thêm ở `v3`):**
  - Mạn hông áo góc nghiêng (`±90°`) vẫn còn dải xám mịn do nội suy xóa tay của bước scan thân `v1`, và mép hông quần ống rộng (`y ≈ 0.70 m`) còn hơi vuông cạnh + 1–2 chấm sợi nhỏ sát cổ chân mặt sau `180°`.
