# Phân tích Baseline `v1` & Quyết định Cải thiện Digital Twin 3D — Thuận (`thuan`)

- **Phiên bản đánh giá:** `thuan v1` (đầu `npc_heads_scan/thuan.{json,png}` + thân `npc_bodies_scan/thuan.{json,png}` sau fix `armL`)
- **Ngày đo:** 2026-12-06
- **Prompt log:** [v0007_measure-thuan-v1-baseline.md](../../../docs/prompts/v0007_measure-thuan-v1-baseline.md)
- **Tài liệu chuẩn áp dụng:** [RULE.md](../../../RULE.md) · [FLOW.md](./FLOW.md) · [EVALUATION.md](./EVALUATION.md)
- **Bằng chứng số liệu thô:** [baseline_v1_metrics.json](../thuan/v1/baseline_v1_metrics.json) · [thuan_preview.png](../thuan/v1/thuan_preview.png) · [thuan_3d_godot.mp4](../thuan/v1/thuan_3d_godot.mp4) · Mốc so sánh: [manh_preview.png](../thuan/v1/ref/manh_preview.png) · [huy.mp4](../thuan/v1/ref/huy.mp4) *(số đo `tien` lưu tại `baseline_v1_metrics.json`)*
- **Kết luận Release Gate `v1`:** **`FAIL`** — Chưa đạt chuẩn triển khai (còn **10 Hard Gate FAIL** và **2 Soft Gate FAIL**).

---

[STATUS: COMPLETED]

## 1. Bảng Điểm Baseline `v1` Toàn diện (`thuan` vs mốc `manh` & `tien`)

### 1.1. Tầng Build (`B-01..B-09`)

| Mã | Metric | Ngưỡng PASS | `thuan v1` | Kết luận |
|---|---|---|---:|---|
| `B-01` | `head_tu_fit_pct` | `≥ 80.0%` | `86.1%` | **PASS** |
| `B-02` | `head_tu_median_mm` | `≤ 0.20 mm` | `0.05 mm` | **PASS** |
| `B-03` | `head_tu_p95_mm` | `≤ 0.80 mm` | `0.34 mm` | **PASS** |
| `B-04` | `head_lm_missing_depth` | `== 0` | `0 / 68` | **PASS** |
| `B-05` | `head_uv_coverage_pct` | `≥ 75.0%` | `83.5%` | **PASS** |
| `B-06` | `head_lm_reproj_err_px` | `≤ 10.0 px` | `9.68 px` | **PASS** *(sát ngưỡng)* |
| `B-07` | `body_vh_silhouette_err_px` | `≤ 5.0 px` | `3.71 px` | **PASS** |
| `B-08` | `body_icp_head_mm` | `≤ 5.0 mm` | `3.43 mm` | **PASS** |
| `B-09` | `video_completeness` | `== 450` (`15.0s`) | `143 / 450` (`4.77s`) | **FAIL (Hard)** |

### 1.2. Tầng Hình học, Khớp cổ, Tóc, Mặt & Skinning đi bộ 8 pha (`G-01..G-15`)

| Mã | Metric | Gate | Ngưỡng PASS | **`thuan v1`** | `manh` (mốc) | `tien` (mốc) | Kết luận `thuan v1` |
|---|---|---|---|---:|---:|---:|---|
| `G-01` | `neck_gap_p95 / max (mm)` | Hard | `≤ 2.0 / ≤ 4.0` | `12.79 / 15.29` | `10.80 / 12.15` | `16.12 / 20.71` | **FAIL** *(nguyên nhân đo & độ dày cổ)* |
| `G-02` | `neck_hole_px_pct (±90°)` | Hard | `== 0.0%` (`>0.2%` FAIL) | `0.451%` | `0.261%` | `0.148%` | **FAIL** *(gấp 1.7× `manh`, 3× `tien`)* |
| `G-03` | `neck_skin_deltaE` (raw → tinted) | Hard | `≤ 5.0` | `3.25 → 5.01` | `0.93 → 12.35` | `3.64 → 3.90` | **FAIL sát ngưỡng** (`neck_color_ratio` làm tệ hơn raw!) |
| `G-04` | `hair_glare_pct` | Hard | `≤ 1.0%` | **`1.517%`** | `2.492%` | **`0.029%`** | **FAIL** *(gấp 52× `tien`)* |
| `G-05` | `hair_luma_std` | Soft | `≤ 12.0` | `12.84` | `18.81` | `11.66` | **WARN** |
| `G-06` | `eye_band_prot_max (mm)` | Soft | `≤ 4.0` (`>7.0` FAIL) | **`7.88 mm`** | `2.55 mm` | `2.49 mm` | **FAIL (3.1× mốc không kính)** |
| `G-07` | `head_neck_tilt_deg` | Hard | `≤ 5.0°` | `1.36°` | `2.30°` | `4.73°` | **PASS** *(tốt nhất trong 3 mẫu)* |
| `G-08` | `connected_components` (đỉnh rời) | Hard | `== 1` (`0`) | **`2` (`168` đỉnh)** | `1` (`0`) | `1` (`0`) | **FAIL (chỉ mình Thuận bị!)** |
| `G-09` | `arm_sym_ratio` | Hard | `≥ 0.70` | **`0.8747`** | `0.8660` | `0.8045` | **PASS** *(tốt nhất trong 3 mẫu)* |
| `G-10` | `leg_sym_ratio` | Hard | `≥ 0.80` | **`0.8706`** | `0.8293` | `0.2865` | **PASS** *(tốt nhất trong 3 mẫu)* |
| `G-11` | `floor_offset_m` (`\|y_min\|`) | Hard | `≤ 0.015 m` | **`0.0268 m`** | `0.0117 m` | `0.0168 m` | **FAIL (2.68 cm — gần gấp đôi ngưỡng)** |
| `G-12` | `silhouette_iou_real` (`0/45/90/180°`) | Hard | `≥ 0.85` | `0.5514` | — | — | **FAIL** *(khác FOV 50° vs phone + dáng áo/quần)* |
| `G-13` | `walk_edge_stretch_p95` | Hard | `[0.80, 1.25]` | **`1.1663`** | `1.4502` | `2.2125` | **PASS** *(vượt trội `manh` & `tien`)* |
| `G-14` | `walk_flipped_tris_pct` | Hard | `== 0.0%` (`>0.1%` FAIL) | `0.410%` | `1.007%` | `4.290%` | **FAIL** *(nhưng sạch hơn `manh` 2.5×, `tien` 10×)* |
| `G-15` | `trunk_arm_pull_p98_mm` | Hard | `≤ 15.0 mm` | `41.04 mm` | `72.20 mm` | `73.47 mm` | **FAIL** *(nhưng thấp hơn `manh`/`tien` ~43%)* |

### 1.3. Tầng AI Sim↔Real & Perceptual (`A-01..A-06`, `P-01..P-03` trên 60 ảnh thật `Thuận/thuận_3a`)

| Mã | Metric | Gate | Ngưỡng PASS | **`thuan v1`** | Trần `Real↔Real` (`thuận_3a`) | Mốc `manh` | Kết luận |
|---|---|---|---|---:|---:|---:|---|
| `A-01` | `yolo_sim_recall` (`Hosp YOLO v6`) | Hard | `≥ 95.0%` | **`75.0%`** (`6/8`, conf `0.557`) | Real: `81.7%` | `96.7%` | **FAIL** *(bỏ sót 100% góc `180°`: `idle_v180` & `walk_v180`)* |
| `A-02` | `yunet_sim_recall` (`0°, 45°`) | Hard | `≥ 95.0%` | **`100.0%`** (`4/4`) | Real: `51.6%` | `100.0%` | **PASS** |
| `A-03` | `sface_paired_cos` (`0°, 45°`, close) | Hard | `≥ 0.45` *(OpenCV `0.363`)* | `0.365` *(close `0°`: **`0.4816`**, max `0.538`)* | **`0.532`** | `0.473` *(R↔R `0.851`)* | **FAIL** *(mean `0.365 < 0.45`; gần trần `R↔R 0.532`)* |
| `A-04` | `sface_rank1_11way` | Hard | `≥ 80.0%` (`1–3m`) | `PENDING_CAPTURE` | — | `57.1% / 73.3%` | Chờ chạy `capture_benchmark.gd` trong VNC |
| `A-05` | `osnet_paired_cos` (`0/45/90°`) | Hard | `≥ 0.65` | **`0.5552`** (`v0=0.53, v45=0.60, v90=0.54`, `v180=miss`) | `0.743` | `0.666` *(R↔R `0.962`)* | **FAIL** *(kém mốc `0.095` + mất `v180`)* |
| `A-06` | `far_stranger_pct` | Hard | `≤ 1.0%` | `PENDING_CAPTURE` | — | `0.0%` | Chờ chạy `capture_benchmark.gd` trong VNC |
| `P-01` | `lpips_body_paired` | Soft | `≤ 0.25` | `N/A` *(chưa cài `lpips` trong `.venv`)* | — | — | Cần cài hoặc thay bằng `OSNet + SSIM + ΔE` |
| `P-02` | `ssim_face_frontal` (`close_v0` vs `2m 0°`) | Soft | `≥ 0.65` | **`0.2860`** | — | — | **FAIL** *(chưa căn 5-point affine + khác ánh sáng)* |
| `P-03` | `clothing_deltaE` (Áo / Quần) | Hard | `≤ 8.0` (`>14` FAIL) | **`13.01`** (Áo **`15.48`**, Quần **`10.55`**) | — | — | **FAIL NẶNG** *(áo đen bị bệt tối, quần trắng bị xám)* |

---

## 2. Truy nguyên Bằng chứng Kỹ thuật (Root-Cause Diagnosis)

### 2.1. Vệt đen trên cổ trái (`00:01` video) & Loang xám sau gáy (`G-04 = 1.52%`) — **SMOKING GUN**
So sánh ảnh chẩn đoán UV tóc của Thuận với Tiên:

![Phát hiện lỗi tô đen cổ trái và mảng chói tóc trên Thuận](../thuan/v1/diag/hair_glare_diag_thuan.png)

![So sánh với bản Tiên đạt hair_glare = 0.03%](../thuan/v1/diag/hair_glare_diag_tien.png)

![Kiểm tra hình học khớp cổ 2 góc ±90° của Thuận](../thuan/v1/diag/neck_seam_diag_thuan.png)

- **Bằng chứng 1 (`neck_seam_diag_thuan.png`):** Khớp hình học đầu và thân thực tế **chồng kín nhau** (vùng xanh lá nhạt), không có lỗ thủng xuyên qua cổ.
- **Bằng chứng 2 (`hair_glare_diag_thuan.png` góc dưới-trái):** Vệt đen dài trên cổ trái ở video `00:01` **100% là lỗi texture do `project_frames.py` (dòng 199)**:
  - Điều kiện `hair_uv[m] = (P[:, 2] < -15.0) | (P[:, 1] > 55.0)` **quét nhầm xuống vùng da cổ dưới tai (`y < -20 mm`)**, khiến `glare = hair_uv & (S < 55) & (V > 65)` tưởng da cổ sáng là chói đèn trên tóc và **tô đè thành mảng đen `[28, 28, 30]` ngay giữa cổ trái**!
  - Đồng thời vùng đỉnh/hông sau gáy có mảng ánh sáng tường xanh-xám (`HSV_S ≈ 55–90`) lọt qua bộ lọc cũ → `hair_glare_pct = 1.52%` (gấp **52×** `tien` `0.03%`).
- **Bằng chứng 3 (`G-03 neck_skin_deltaE`):** Bản gốc trước khi nhân hệ số màu chỉ lệch `3.25` (**PASS**), nhưng `neck_color_ratio = [0.8165, 0.8731, 0.8385]` đã làm tối da đầu quá tay đẩy sai lệch lên `5.01` (**FAIL**).

### 2.2. Mảnh lưới trôi nổi (`G-08 = 2`, 168 đỉnh) & Hở sàn (`G-11 = 2.68 cm`)
- Chỉ duy nhất **Thuận** có thành phần liên thông thứ 2 (`168` đỉnh rời) và `|y_min| = 0.0268 m` (`manh = 1 / 0.0117 m`, `tien = 1 / 0.0168 m`). Lỗi phát sinh sau bước gọt Visual Hull không lọc lại thành phần liên thông lớn nhất và không chuẩn hóa lại `y_min = 0` sau khi gọt viền sàn.

### 2.3. YOLO bỏ sót 100% góc sau lưng (`A-01 = 75%`, miss `idle_v180` & `walk_v180`) + Lệch màu quần áo (`P-03 = 15.48 / 10.55`)
- Ở mặt sau (`180°`), áo thun đen của Thuận bị bệt đen đặc mất tương phản (`shirt_deltaE = 15.48`) và quần trắng bị ngả xám tối (`pants_deltaE = 10.55`). Kết quả: **Hospital YOLO v6 bỏ sót hoàn toàn cả `idle_v180` lẫn `walk_v180`**, kéo tụt đồng thời `A-01` (`75% < 95%`) và `A-05 OSNet` (`0.555 < 0.65`).

### 2.4. Gọng kính lồi `7.88 mm` (`G-06`) & Giới hạn dữ liệu nguồn trên `SFace` (`A-03 = 0.365`)
- `G-06 eye_band_prot_max = 7.88 mm` — **gấp 3.1×** mẫu không kính (`manh = 2.55 mm`, `tien = 2.49 mm`). Trên `hair_glare_diag_thuan.png` thấy rõ gọng kính bị kéo méo theo topology khuôn mặt trần FaceScape TU.
- Đáng chú ý: ngay cả trần **`Real↔Real` SFace** của ảnh thật `thuận_3a` cũng chỉ đạt **`0.532`** (so với `manh` `0.851`), và `YuNet` ảnh thật chỉ đạt `51.6%` — chứng tỏ **việc đeo kính gọng dày + phản sáng kính trong nguồn dữ liệu gốc** là nút thắt lớn của `A-03`. Tuy vậy ở góc cận chính diện (`close_v0` vs `2m 0°`), `SFace` của Thuận vẫn đạt **`0.4816`** (vượt ngưỡng `0.45`!).

### 2.5. Điều đáng giữ nguyên (KHÔNG cần đập đi làm lại)
- **Skinning đi bộ của Thuận (`v1`) đang tốt nhất trong cả 3 mẫu trên máy:**
  - `G-09 arm_sym = 0.875`, `G-10 leg_sym = 0.871`, `G-13 stretch_p95 = 1.166` (**PASS**, trong khi `manh = 1.450`, `tien = 2.213`), `G-14 flipped = 0.41%` (thấp hơn `manh` 2.5×, `tien` 10×), `G-15 trunk_pull = 41.0 mm` (thấp hơn `manh`/`tien` 43%).
  - → **Quyết định kỹ thuật:** Giữ nguyên nền `run_scan_body_thuan.py`, chỉ bổ sung bước sửa mục tiêu (`G-08`, `G-11`, `G-03`, `P-03`, và nhẹ tay smooth vùng vai/nách cho `G-14`).

---

## 3. Ma trận Quyết định Cải thiện cho Phiên bản `v2` (Thứ tự ưu tiên theo tác động / chi phí)

| Ưu tiên | Hạng mục sửa (`thuan v2`) | Metric mục tiêu cải thiện | Cách làm kỹ thuật cụ thể (không sửa file chung) | Thời gian dự kiến |
|---|---|---|---|---|
| **P0-1** | **Fix texture đầu 4K (`project_frames` wrapper cho Thuận)** | Xóa 100% vệt đen cổ trái; `G-04 hair_glare_pct: 1.52% → ≤ 0.2%`; `G-05 stdL ≤ 12.0` | Tạo `thuan_head/run_project_frames_thuan.py`: giới hạn `hair_uv` chỉ lấy `P[:, 1] > -10.0` (chặn tuyệt đối vùng da cổ!), mở rộng khử chói & khử loang xanh xám tường vùng đỉnh/gáy → xuất lại `npc_heads_scan/thuan.{json,png}` | ~20 phút (hoặc ~30 giây nếu xử lý trực tiếp trên `tu/1_neutral.jpg` + `1_neutral_oc.jpg` đã chiếu sẵn!) |
| **P0-2** | **Fix lưới & màu thân (`run_scan_body_thuan.py v2`)** | `G-08: 2 → 1` (0 đỉnh rời); `G-11: 0.0268 → 0.000 m`; `G-03: 5.01 → ≤ 3.3`; `P-03: 15.48/10.55 → ≤ 8.0`; `A-01: 75% → 100%` | (1) Giữ duy nhất thành phần liên thông lớn nhất (xóa 168 đỉnh trôi nổi); (2) Dịch `y -= y_min` chạm sàn tuyệt đối `0.000 m`; (3) Kẹp `neck_color_ratio` về gần `[0.95..1.05]` theo đo ΔE2000 thực tế; (4) Nâng gamma/lift vùng tối áo đen & cân trắng quần trong `npc_bodies_scan/thuan.png` khớp trung vị CIELAB của ảnh thật `thuận_3a` | ~1 phút |
| **P1-1** | **Render lại `thuan_preview.png` + Video đủ `450/450` frame + Benchmark 30 frame (`capture_benchmark.gd`) trên RealVNC** | `B-09: 143 → 450`; đo đủ `A-01..A-06` (kể cả `Rank-1` & `FAR`) | Chạy lại script 1-click trên RealVNC không đóng cửa sổ sớm → đo lại toàn bộ `eval_render_quality.py` tạo bảng so sánh **`v1` vs `v2`** | ~3 phút |
| **P2 (Quyết định nguồn dữ liệu)** | **Xử lý gọng kính (`G-06 = 7.88 mm`, `A-03 = 0.365`)** | `G-06: 7.88 → ≤ 3.0 mm`; `A-03: 0.365 → ≥ 0.45` | **Chờ kỹ sư quyết định 1 trong 2 phương án:**<br>• **PA1 (Nhanh, giữ video cũ):** Chấp nhận `WAIVER` cho `G-06` do video gốc có kính, chỉ tối ưu P0-1 + P0-2 + P1-1.<br>• **PA2 (Đạt chuẩn tuyệt đối):** Quay lại 1 video cận mặt `Thuận_1_nokinh.mp4` (40s, **tháo kính**) rồi chạy lại riêng Chặng A. | PA1: `0 phút`<br>PA2: quay lại + 25 phút |
