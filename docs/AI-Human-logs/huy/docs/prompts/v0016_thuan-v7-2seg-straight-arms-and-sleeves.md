# Prompt Log v0016 — `thuan v7`: Sửa Dứt Điểm Tay Zíc-Zắc thành Tay 2 Đoạn Thẳng Giải Phẫu (`Vai → Khuỷu → Bàn Tay`) + Tay Áo Đối Xứng

- **Thời gian:** 2026-12-08 (`09:33 → 09:58 +07:00`)
- **Phạm vi:** Riêng nhân vật **Thuận (`thuan`)** — **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/record_twin_video.*`, `tools/capture_benchmark.gd`).
- **Tài liệu tham chiếu:** [render-evaluator.md](../../rules/render-evaluator.md) *(v2.0)* · [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md) · [v0015](v0015_thuan-v6-v4-rig-watertight-clothing.md)

---

[STATUS: COMPLETED]

## 1. Tiếp nhận Lỗi từ Kỹ sư & Phân tích 3 Nguyên nhân Gốc của Cánh Tay Zíc-Zắc (`v6`)

Sau khi xem video `thuan v6`, Kỹ sư khoanh vàng 3 khung hình (`f=310`, `f=350`, `f=390`) và chỉ ra trực tiếp:
> *"tay bị biến thành đường zíc-zắc, sửa tay thành như thực chứ, có 2 đoạn, vai đến khuỷu, khuỷu đến bàn tay. Vấn đề là gì, bạn cần vẽ vai đến khuỷu tay để trùng với tay áo đúng không, đảm bảo animation đúng. làm xong phải nêu vấn đề đang tay."*

Đo trực tiếp tọa độ 3D cánh tay, ống tay áo và khớp xương Rocketbox (`rb_human_m06.json`) của `thuan v6` cho thấy **đúng 3 nguyên nhân gốc**:
1. **Tự chèn điểm gãy giả thứ 3 (`P_slv` tại `y = 1.18 m`) thay vì 2 đoạn thẳng thật (`Vai → Khuỷu → Cổ tay`):**
   - Do ống tay áo trái trên file scan gốc bị phồng rộng ra ngoài (`x_max = +0.379 m`), code `v6` đặt thêm điểm `P_slv = (+0.301, 1.180, -0.011)` kéo tâm bắp tay lệch ra theo tay áo phồng, rồi ngay `6 cm` bên dưới lại giật ngược về khuỷu `P_el = (+0.263, 1.132, -0.050)`.
   - Độ lệch ngang **`Δx = -3.8 cm`, `Δz = -3.9 cm` (`5.4 cm` trong `6 cm` chiều cao)** tạo ra **góc gấp zíc-zắc `42°`** ngay miệng tay áo trái kể cả lúc đứng yên (`f=310, f=350`).
2. **Tâm khuỷu lưới lệch `5.5 cm` so với khớp xoay xương thật (`Bip01 Forearm`) + bước ép `_clamp_arm_inside_sleeve`:**
   - Khi đi bộ cánh tay trái vung ra trước và gập khuỷu `35°` (`f=390`), khớp xoay quanh xương thật `[+0.246, 1.132, -0.059]` trong khi bắp tay lưới bị lệch trục và bị ép khấc ngang tại `y = 1.17 m` → khuỷu tay biến dạng gấp khúc hình chữ Z.
3. **Mép dưới tay áo (`y = 1.15 m`) chỉ bám `5%` xương `UpperArm`:**
   - Hàm cũ `w_y = smoothstep(1.135, 1.185, y)` làm miệng tay áo bị khựng lại (`5%`) trong khi phía trên `y = 1.20 m` xoay `85%`, khiến tay áo phồng méo khi vung tay.

---

## 2. Giải pháp trên `thuan v7` (`run_scan_body_thuan_v7.py`)

Giữ nguyên 100% quần áo kín lỗ (`unintended_open_edges = 0`), dép Crocs thẳng hàng ống quần, đầu/kính/mouth bag và khớp cổ `0.402 mm` của `v6`, đồng thời thay thế hoàn toàn hệ cánh tay & tay áo bằng kiến trúc giải phẫu 2 đoạn:

1. **Cánh tay 2 đoạn thẳng chuẩn giải phẫu trùng chính xác trục xương Rocketbox:**
   - **Đoạn 1 (Vai → Khuỷu):** Đường thẳng theo đúng trục xương `Bip01 {L/R} UpperArm → Bip01 {L/R} Forearm` (chỉ lùi nhẹ đầu ẩn sâu bên trong hốc vai `-1.8 cm / -1.0 cm` theo `-Z` và thu nhỏ bán kính mượt phần ẩn trong áo `y > 1.21 m` để không bao giờ xuyên mặt trước tay áo khi vung mạnh `+35°`).
   - **Đoạn 2 (Khuỷu → Cổ tay / Bàn tay):** Đường thẳng từ đúng khớp khuỷu `Bip01 {L/R} Forearm` xuống tâm cổ tay `Bip01 {L/R} Hand` hàn liền bàn tay 5 ngón.
   - **Mặt cắt trực giao & trọng số khớp khuỷu đúng tâm:** Các vòng mặt cắt vuông góc trực giao theo trục từng đoạn (hết méo nghiêng); xóa bỏ hoàn toàn điểm giả `P_slv` và bước kẹp khấc `_clamp_arm_inside_sleeve`; dải chuyển trọng số `UpperArm ↔ Forearm` đặt đúng tâm khớp khuỷu `Bip01 Forearm` (`50%/50%` tại `s = s_el`).
2. **Thu gọn đối xứng 2 ống tay áo ôm đúng trục `Vai → Khuỷu`:**
   - Đưa ống tay áo trái bị phồng gọn vào trong `-3.0 cm X`, lùi `-2.8 cm Z` (cân xứng với tay áo phải) và đẩy nhẹ mặt trước tay áo phải `+1.8 cm Z` để tạo khoảng hở tự nhiên không cần ép méo bắp tay.
3. **Nâng trọng số `UpperArm` xuống sát miệng tay áo (`y = 1.14 m`):**
   - Đổi `w_x = smoothstep(0.175, 0.225, |x|)`, `w_y = smoothstep(1.105, 1.142, y)` với biên độ `0.92` → toàn bộ ống tay áo từ vai xuống sát mép miệng áo vung đồng bộ với cánh tay ở mọi pha đi bộ.

---

## 3. Kết quả Thực đo & Kiểm mắt Trực tiếp trên Godot `thuan v7`

- **Asset & Container:**
  - [thuan_preview.png](../../feat/render-3d/thuan/v7/thuan_preview.png) (`1,086,102 B`, SHA-256 `65b2f125...39727926`)
  - [thuan_3d_godot.mp4](../../feat/render-3d/thuan/v7/thuan_3d_godot.mp4) (`9,766,186 B`, `450/450` frames, `15.0s`, `1280×720`, `yuv420p`, `bt709`, `REC-01 MAE = 3.641`, SHA-256 `5ec2c37d...324a03aa`)
  - [v7_final_metrics.json](../../feat/render-3d/thuan/v7/v7_final_metrics.json) · [timeline.json](../../feat/render-3d/thuan/v7/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/thuan/v7/camera_matrix_per_frame.json) · `16` file lossless tại [lossless/](../../feat/render-3d/thuan/v7/lossless/)

| Hạng mục | `thuan v6` | **`thuan v7`** | Đánh giá trực quan |
|---|---|---|---|
| **Hình dạng cánh tay (`f=310, 350, 390`)** | Zíc-zắc `42°` dưới tay áo trái | **2 đoạn thẳng tự nhiên (0 zíc-zắc)** | Hết hoàn toàn gấp khúc chữ Z ở cả đứng & đi bộ |
| **Độ cân đối tay & tay áo (`G-09` / `G-12`)** | `0.7729` / `0.5571` | **`0.8539` / `0.5633`** | 2 tay áo cân xứng, ôm đúng trục vai–khuỷu |
| **Liền mạch khi walk (`V-07` 4/4 lossless mask)** | `1` (mép tay áo trái hơi phồng) | **`1` (tay áo ôm gọn, 0 xuyên)** | Xem [walk_peak.png](../../feat/render-3d/thuan/v7/lossless/walk_peak.png) & [v7_walk_6phases_godot.png](../../feat/render-3d/thuan/v7/diag/v7_walk_6phases_godot.png) |
| **Lỗ áo quần & Khớp cổ & Chân/Dép** | `0` lỗ / `0.402 mm` / thẳng hàng | **`0` lỗ / `0.402 mm` / thẳng hàng** | Bảo toàn 100% thành quả `v6` |
| **Nhận diện `Sim ↔ Real` (`A-03` / `A-04` / `A-05`)** | `0.305` / `100%&92.3%` / `0.541` | **`0.3375` (`max 0.552`) / `100%&92.31%` / `0.5506`** | `A-03`, `A-05`, `G-12` đều đạt mức **cao nhất** từ `v1–v7` |

### Ảnh So sánh Trước/Sau & Đa Khoảng cách (`render-evaluator.md v2.0`):
- **So sánh đúng 6 khung hình video (`v6` trên vs `v7` dưới, gồm đúng `f=310, 350, 390` bạn khoanh):** [compare_v6_vs_v7_arms_video.png](../../feat/render-3d/thuan/v7/compare_v6_vs_v7_arms_video.png)
- **So sánh 10 góc preview `v6` vs `v7`:** [compare_v6_vs_v7_preview.png](../../feat/render-3d/thuan/v7/compare_v6_vs_v7_preview.png)
- **Chuỗi 6 pha bước đi Godot & tự kiểm 6 góc cận tay:** [v7_walk_6phases_godot.png](../../feat/render-3d/thuan/v7/diag/v7_walk_6phases_godot.png) · [v7_arm_zigzag_check.png](../../feat/render-3d/thuan/v7/diag/v7_arm_zigzag_check.png) · [walk_peak.png](../../feat/render-3d/thuan/v7/lossless/walk_peak.png)
- **5 lưới `Real vs Sim` (`1m–5m`):** [1m](../../feat/render-3d/thuan/v7/compare_real_vs_sim_1m.png) · [2m](../../feat/render-3d/thuan/v7/compare_real_vs_sim_2m.png) · [3m](../../feat/render-3d/thuan/v7/compare_real_vs_sim_3m.png) · [4m](../../feat/render-3d/thuan/v7/compare_real_vs_sim_4m.png) · [5m](../../feat/render-3d/thuan/v7/compare_real_vs_sim_5m.png)

### Công khai minh bạch các chỉ số còn lệch ngưỡng cũ:
- Giữ nguyên nguyên tắc chống Goodhart (`render-evaluator.md v2.0`): các chỉ số nội bộ `G-13 = 1.2574`, `G-14 = 0.4427%`, `G-15 = 52.86 mm` (do xoay hông tự nhiên `v4`), `G-18 upper = 8.24 / 8.46 cm` (forearm `6.90 / 6.71 cm`), `A-01 = 75.0%` / `A-02 = 75.0%` (trên 8 panel phụ), `A-06 FAR_sim = 7.78%`, `P-03 = 13.27` được báo cáo đầy đủ không che giấu.
