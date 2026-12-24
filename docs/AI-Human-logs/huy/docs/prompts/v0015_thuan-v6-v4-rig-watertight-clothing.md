# Prompt Log v0015 — `thuan v6`: Khôi phục 100% Animation Tay/Chân `v4` + Vá Kín Lỗ Áo Quần + 5 Lưới Real-vs-Sim (`1m–5m`)

- **Thời gian:** 2026-12-08 (`06:26 → 08:08 +07:00`)
- **Phạm vi:** Riêng nhân vật **Thuận (`thuan`)** — **0 sửa đổi** file dùng chung (`scan_body.py`, `reconstruct_gaps.py`, `npc_face.gd`, `tools/record_twin_video.*`, `tools/capture_benchmark.gd`).
- **Tài liệu tham chiếu:** [QA_REPORT_THUAN_V5.md](../../feat/render-3d/eval/thuan_v5/QA_REPORT_THUAN_V5.md) · [render-evaluator.md](../../rules/render-evaluator.md) *(v2.0)* · [EVALUATION.md](../../feat/render-3d/docs/EVALUATION.md)

---

[STATUS: COMPLETED]

## 1. Tiếp nhận Phản hồi Kỹ sư & Chẩn đoán Sai sót ở `v5.1`

Sau khi Kỹ sư chạy render thử bản trung gian `v5.1` trên RealVNC và phản hồi trực tiếp:
> *"bản thuan_5_v1 tệ quá tay bị gãy, bàn chân thì lệch, bạn render lại tay và chân di chuyển animation như mục v4... giờ bạn chỉ cần lấy bản v4 mà cải tiến sang v6 không làm áo quần lủng lỗ tập trung 1 việc này"*

### Nguyên nhân gốc 2 lỗi nặng ở `v5.1` (đã đối chiếu trực tiếp ảnh render + code):
1. **Tay trái bị gãy tại khuỷu (`y ≈ 1.18 m`) trong `walk_peak.png`:**
   - Do thêm công thức tự chế `t_sh_sp1 = 0.80 * smoothstep(1.19, 1.40, y)` gán trọng số `Spine1` lên phần bắp tay trần, khiến bắp tay trên bị ghim vào thân trong khi khuỷu tay (`y = 1.14 m`) vung `+30°` theo `UpperArm`.
   - Ảnh tự kiểm trước khi render `v5.1` chỉ soi `yaw = +45° / +90°`, bỏ sót `yaw = -45°` là góc trực diện vào cánh tay trái.
2. **Bàn chân & dép Crocs lệch khỏi ống quần:**
   - Hai nguyên nhân chồng nhau: (a) hàm `làm suông 2 ống quần` trong `reconstruct_gaps.py` sửa tại chỗ `v[:n_base_v]` sau khi Crocs đã ghép ở vị trí ống quần cũ (làm ống quần trái dịch `-5.57 cm`, phải dịch `+6.54 cm` theo trục X); (b) ghi đè `retargeted_skel[Bip01 L/R Foot]` tách khỏi `Calf` làm tâm xoay cổ chân khác với ống quần khi bước.

---

## 2. Kiến trúc `thuan v6` (`run_scan_body_thuan_v6.py`)

Xây dựng `v6` bằng cách **lấy nguyên 100% animation tay/tay áo/chân/dép của `v4`** kết hợp **vá kín 100% lỗ áo quần** và **khóa nguyên các phần đã đạt chuẩn từ `v5`**:

1. **Giữ nguyên 100% Rig & Animation `v4`:**
   - **Tay trần:** Thuần 3 xương `[UpperArm, Forearm, Hand]` (0% `Spine1` trên bắp tay), nối liên tục lên sâu trong vai (`y = 1.40 m`) + kẹp khoảng hở an toàn `16 mm` bên trong thành tay áo đen (diệt triệt để lỗi tay phải đâm xuyên mặt trước tay áo `425 px` ở `v4`).
   - **Tay áo ngoài:** Dùng đúng công thức `v4` `0.85 * smoothstep(0.195, 0.255, abs_xb) * smoothstep(1.135, 1.185, y)` → cả 2 tay áo vung tự nhiên cùng cánh tay trong mọi pha đi bộ (`V-07 = 1`).
   - **Chân & Dép Crocs:** Giữ nguyên hệ xương `_orig_rig` (`retargeted_skel[Bip01 L/R Foot]` không bị ghi đè) + đo tâm ống quần trước và sau `_orig_rig`, tự động dịch XZ dép Crocs khớp chính xác (`dL = (-5.57, 0.00) cm`, `dR = (+6.54, -0.02) cm`).
   - **Cô lập cKDTree & khóa háng hẹp:** Tách riêng áo (`y >= 0.80`) và quần (`y < 0.80`) khi nội suy weight + xóa dư `Thigh` trên gấu áo (`y >= 0.765..0.815`) + khóa háng hẹp `|x| < 0.058` → hết vạt đen dưới đũng khi `walk`.
2. **Tập trung Vá Kín 100% Lỗ Áo Quần & Làm Mịn Bề Mặt:**
   - Không xóa tam giác vùng quần (`y < 0.86 m`), bảo vệ mép lưng áo đen (`~is_dark_shirt | abs_x > 0.238`), tô bù vết da bên hông quần (`48,618 px`) và dọc 2 bên sườn áo đen (`66,074 px`, bảo toàn 100% hình gấu Lotso mặt trước).
   - Hàn đỉnh trùng `merge_by_distance(1.2 mm)` (`44,725 → 42,807` đỉnh), vá kín **246 lỗ** (`+2,061` + `+77` tam giác → **`unintended_open_edges = 0`**), bơm đầy hố lõm sau đùi `180°` (`L: 713`, `R: 584` đỉnh), chạy **Welded Taubin fairing** cho toàn bộ quần + 2 bên sườn áo (`25,891` đỉnh), và tính pháp tuyến mượt C1 theo đỉnh hàn.
3. **Khóa Nguyên các Neo tốt từ `v5`:**
   - Đầu + kính mảnh `1.45 mm` + `mouth_bag = 480 tris`, khớp cổ `G-01 p95 = 0.402 mm`, `G-03 = 0.88`, ranh giới gấu áo–quần sạch sương trắng, recorder QA-grade `yuv420p bt709`.

---

## 3. Kết quả Đo thực tế & Kiểm mắt trên Render Godot `thuan v6`

- **Asset & Container:**
  - [thuan_preview.png](../../feat/render-3d/thuan/v6/thuan_preview.png) (`1,087,343 B`, SHA-256 `9772f0ce...10716`)
  - [thuan_3d_godot.mp4](../../feat/render-3d/thuan/v6/thuan_3d_godot.mp4) (`9,765,472 B`, `450/450` frames, `15.0s`, `1280×720`, `yuv420p`, `bt709`, `REC-01 MAE = 3.572`, SHA-256 `ebd9b079...66f521e`)
  - [v6_final_metrics.json](../../feat/render-3d/thuan/v6/v6_final_metrics.json) · [timeline.json](../../feat/render-3d/thuan/v6/timeline.json) · [camera_matrix_per_frame.json](../../feat/render-3d/thuan/v6/camera_matrix_per_frame.json) · `16` file lossless tại [lossless/](../../feat/render-3d/thuan/v6/lossless/)

| Hạng mục | `thuan v4` | `thuan v5` | **`thuan v6`** | Ghi chú kiểm mắt trực tiếp |
|---|---|---|---|---|
| **`V-07` Continuity (`walk_peak_mask.png`)** | `1` | `2` *(FAIL: tay trái lìa `2,617 px`)* | **`1` (4/4 mask)** | Tay & chân liền mạch hoàn toàn ở mọi pha `walk` |
| **Lỗ thủng tĩnh áo quần (`open_edges`)** | `282 / 290 px` lỗ đùi | `0` *(nhưng có hố lõm đùi `180°`)* | **`0` (vá 246 lỗ)** | Đùi `±90°` & lưng `180°` kín đặc, mịn, 0 khấc vuông |
| **Xuyên mặt trước tay áo phải (`close_v0`)** | `425 px` | `0 px` | **`0 px`** | Mặt trước tay áo đen sạch hoàn toàn |
| **Lệch dép Crocs & chạm sàn (`G-11`)** | `-1.73 cm` | `0.00 cm` | **`0.0105 m` (`-1.05/-0.60 cm`)** | Dép nằm chính giữa 2 ống quần cả `IDLE` & `WALK` |
| **Khớp cổ (`G-01 p95` / `G-03`)** | `12.82 mm` / `6.4` | `0.402 mm` / `0.88` | **`0.402 mm` / `0.88`** | Không còn lỗ lưỡi liềm dưới cằm, miệng tối kín |
| **`G-17a` / `G-17b` (Ống quần & đầu gối)** | `min 0.880` | `[0.962, 1.164]` / `0.906` | **`[1.017, 1.158]` / `0.904`** | 8/8 lát đạt chuẩn quần ống rộng |
| **`G-18` (Cẳng tay / Bắp tay cm)** | `R=5.38` | `L=7.02/8.64 R=6.73/8.70` | **`L=6.42/8.66 R=5.99/8.70`** | Cả 2 tay đạt chuẩn |
| **`A-01` YOLO Recall (`8` góc)** | `87.5%` | `75.0%` *(sót lưng `180°`)* | **`87.5%` (`conf=0.625`)** | Bắt lại được góc lưng `180°` |
| **`A-02` YuNet / `A-04` SFace Rank-1** | `100%` / `PENDING` | `100%` / `100% & 92.3%` | **`100%` / `100% & 92.31%`** | `A-06 FAR_real = 0.0%`, `A-03 close_v0 = 0.4055` |
| **`A-05` OSNet Mean (`v180`)** | `0.532` | `0.537` | **`0.5411` (`v180=0.6149`)** | Cao nhất trong tất cả các phiên bản |

### Ảnh So sánh Bắt buộc (`render-evaluator.md v2.0`):
- So sánh bản cũ vs bản mới: [compare_v4_vs_v6_preview.png](../../feat/render-3d/thuan/v6/compare_v4_vs_v6_preview.png) · chuỗi 6 pha đi bộ Godot [v6_walk_6phases_godot.png](../../feat/render-3d/thuan/v6/diag/v6_walk_6phases_godot.png) · lossless [walk_peak.png](../../feat/render-3d/thuan/v6/lossless/walk_peak.png), [idle_p90.png](../../feat/render-3d/thuan/v6/lossless/idle_p90.png), [idle_m90.png](../../feat/render-3d/thuan/v6/lossless/idle_m90.png)
- 5 lưới đối chiếu trực tiếp `Real vs Sim` (`1m–5m`):
  - [compare_real_vs_sim_1m.png](../../feat/render-3d/thuan/v6/compare_real_vs_sim_1m.png)
  - [compare_real_vs_sim_2m.png](../../feat/render-3d/thuan/v6/compare_real_vs_sim_2m.png)
  - [compare_real_vs_sim_3m.png](../../feat/render-3d/thuan/v6/compare_real_vs_sim_3m.png)
  - [compare_real_vs_sim_4m.png](../../feat/render-3d/thuan/v6/compare_real_vs_sim_4m.png)
  - [compare_real_vs_sim_5m.png](../../feat/render-3d/thuan/v6/compare_real_vs_sim_5m.png)
- Kiểm tra trước Godot cả 2 bên (`-45° / +45° / +90°`): [v6_walk_6phases_both_sides.png](../../feat/render-3d/thuan/v6/diag/v6_walk_6phases_both_sides.png) · [v6_back_arms_feet_check.png](../../feat/render-3d/thuan/v6/diag/v6_back_arms_feet_check.png) · [v5_bugcheck_closeups.png](../../feat/render-3d/thuan/v6/diag/v5_bugcheck_closeups.png) · [v5_neck_mouth_verify.png](../../feat/render-3d/thuan/v6/diag/v5_neck_mouth_verify.png)

### Công khai minh bạch các giới hạn còn lại (không che giấu, không đổi ngưỡng):
- Khi giữ nguyên animation tự nhiên của `v4` (chống Goodhart làm lìa tay), một số chỉ số hình học nội bộ của `EVALUATION.md` cũ giữ mức tự nhiên: `G-15` thân đo trong hệ `Spine1` = `52.86 mm` (do hông xoay ngược vai khi bước bộ tự nhiên), `G-14 = 0.3358%`, `G-09 = 0.7729`, `G-16a y_min = -1.05/-0.60 cm` (nhưng `G-11 = 0.0105 m <= 0.015 m` PASS), `A-03 mean = 0.3047`, `A-06 FAR_sim = 7.78%`, `P-03 = 13.32`.
- Ở góc `walk_peak` (`f=205`), mép ngoài tay áo trái hơi phồng nhẹ vài cm khi cánh tay vung lên phía trước — hoàn toàn không đứt rời, không gãy khớp (`V-07 = 1`).
- Trên một số lưới `Real vs Sim` (`2m`, `5m`), nhãn góc `v+0 / v+45 / ...` của hàng `Real` theo đúng tên file gốc trong thư mục `thuận_3a/auto_rename` (có một vài file gốc bị xoay nhãn góc so với tư thế thực tế).
