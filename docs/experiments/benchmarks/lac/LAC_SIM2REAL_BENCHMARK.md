# Benchmark Sim-to-Real — Digital Twin `Lạc` (`lac`, Tay Áo Thật, Cánh Tay Ảnh Thật, Tay 5 Ngón & Giày Sneaker trong Godot)

- **Motivation/Background**: Xác thực toàn diện chất lượng hình học 3D, hệ xương tay 5 ngón (`30` xương ngón) & giày thể thao (`Toe0`), khớp cổ `4K` không sọc tối, tay áo ngắn vải thật có nếp và cánh tay trần chiếu ảnh thật đa góc, cũng như khả năng nhận diện Sim↔Real của NPC digital twin **Lạc (`lac`)** (áo phông cộc tay hồng nhạt cổ tròn, quần nỉ ống rộng xám nhạt, tóc đen cài kính râm trên trán, giày tối màu) trước khi hợp nhất nhánh `antigravity` và bàn giao cho đồng đội.
- **Purpose**: Tổng hợp đầy đủ kết quả benchmark 2 tầng giữa ảnh người thật (`thu-video-3d/Lạc/lac_3a`) và mô phỏng Godot (`lac` + `10` NPC đối chứng = gallery 11 người) trên cùng baseline **`YOLOv26n` (`Pretrained` vs `Fine-tuned`) + `YuNet` + `SFace` + `OSNet x0.25`**, kèm phân tích sai số (`head-cropped 1m`, `rear 180°` của `YOLOv26n FT`, ánh sáng đêm ngoài trời vs hành lang sáng) và khuyến nghị vận hành.
- **Overview Pipeline**:
  - **Tầng 2 (Hình học, Rigging & Texture)**: Kiểm định trực tiếp mesh đầu/thân `lac`, độ khít khớp cổ `NpcFace`, bảo toàn cổ áo thun hồng `360°`, tay áo ngắn + cánh tay trần + bàn tay 5 ngón, độ bám sàn giày `0.0000 m` và video showcase `450/450` khung hình (`15.0 s`).
  - **Tầng 1 (AI Vision Sim↔Real)**: Chạy đánh giá **`36` ảnh thật** (`30` ảnh trong lưới chuẩn `1–5 m` + `6` ảnh ở `6.0 m`) đối chiếu **`336` frame Godot** (`330` frame `1–5 m` cho `11` nhân vật + `6` frame `6.0 m` cho `lac`).
- **Detailed Plan**: §1 Cấu hình Thí nghiệm & Tích hợp Godot; §2 Tóm tắt Kết quả Chính; §3 Đánh giá Hình học 3D, Tay Áo, Cánh Tay, Tay 5 Ngón & Khớp Cổ; §4 Benchmark AI Sim↔Real trên Bộ Ảnh thật `lac_3a`; §5 Nhật ký Tối ưu hóa (`lac_2a` Raw → `lac` Final); §6 Phân tích Lỗi & Khuyến nghị; §7 Danh mục Biểu đồ, Dữ liệu & Bằng chứng.
- **References**: [run_benchmark_lac.py](../../../../data/scans/lac_eval/run_benchmark_lac.py), [capture_benchmark_lac.gd](../../../../data/scans/lac_eval/capture_benchmark_lac.gd), [metrics.json](./metrics.json), [per_frame_results.csv](./per_frame_results.csv), [build_lac_clean.py](../../../../data/scans/lac_eval/build_lac_clean.py), [build_lac_head_photoreal.py](../../../../data/scans/lac_eval/build_lac_head_photoreal.py).
- **Created**: 2026-12-11T11:50:00+07:00
- **Last Updated**: 2026-12-11T11:50:00+07:00

[STATUS: COMPLETED]

---

## Mục lục

- [1. Cấu hình Thí nghiệm & Tích hợp Godot](#1-cấu-hình-thí-nghiệm--tích-hợp-godot)
- [2. Tóm tắt Kết quả Chính (`lac` trong Godot)](#2-tóm-tắt-kết-quả-chính-lac-trong-godot)
- [3. Đánh giá Hình học 3D, Tay Áo, Cánh Tay, Tay 5 Ngón & Khớp Cổ](#3-đánh-giá-hình-học-3d-tay-áo-cánh-tay-tay-5-ngón--khớp-cổ)
- [4. Benchmark AI Sim↔Real trên Bộ Ảnh thật `lac_3a`](#4-benchmark-ai-simreal-trên-bộ-ảnh-thật-lac_3a)
  - [4.1. Heatmaps Cosine Similarity (`YOLOv26n` / `SFace` / `OSNet`)](#41-heatmaps-cosine-similarity-yolov26n--sface--osnet)
  - [4.2. Phân rã theo Khoảng cách (`1.0–6.0 m`) & Góc nhìn (`v+0..v+180`)](#42-phân-rã-theo-khoảng-cách-1060-m--góc-nhìn-v0v180)
- [5. Nhật ký Tối ưu hóa (`lac_2a` Raw → `lac` Final)](#5-nhật-ký-tối-ưu-hóa-lac_2a-raw--lac-final)
- [6. Phân tích Lỗi (Error Analysis) & Khuyến nghị](#6-phân-tích-lỗi-error-analysis--khuyến-nghị)
- [7. Danh mục Biểu đồ, Dữ liệu & Bằng chứng](#7-danh-mục-biểu-đồ-dữ-liệu--bằng-chứng)

---

## 1. Cấu hình Thí nghiệm & Tích hợp Godot

- **Digital Twin `lac` trong Godot**:
  - **Đầu quét (`4K` Photoreal)** (`sim_vision/godot/assets/textures/npc_heads_scan/lac.{json,png}`): dựng bằng [build_lac_head_photoreal.py](../../../../data/scans/lac_eval/build_lac_head_photoreal.py) — **`9,813` vertices**, **`17,714` triangles**, **`0` zero-area UV triangles**, `eye_dist = 70.51 mm`, texture **`4096×4096`**; chiếu ảnh thật đa góc (`4` frontal `reproj ≤ 4.41 px`, `3` left-3/4 `≤ 5.03 px`, `3` right-3/4 `≤ 4.83 px`, EAR ≥ `0.23`), bo tròn chỏm tóc sau gáy, và cấp dải UV riêng (`y ∈ [3856, 4064]`) với 80 px đệm da chống rò mipmap ở cổ đùn.
  - **Thân quét + Tay áo thật + Cánh tay chiếu ảnh thật + Tay 5 ngón + Giày Sneaker** (`sim_vision/godot/assets/textures/npc_bodies_scan/lac.{json,png}`): dựng bằng [build_lac_clean.py](../../../../data/scans/lac_eval/build_lac_clean.py) từ `lac_2a` (`194/194` pose, `mv_cov = 99.1%` / `98.4%` sau tinh chỉnh tay áo) kết hợp cánh tay chiếu ảnh thật (`L: 95.0%`, `R: 96.7%` coverage), bàn tay hi-poly 5 ngón & giày sneaker tối màu từ Rocketbox `human_m06` — **`235,301` vertices**, **`460,871` triangles**, **`52` bones** (`30` xương ngón tay `Finger0..4`, `2` xương mũi giày `Toe0`), atlas **`4096×5120`**, chiều cao đo **`1.8135 m`**.
  - **Khớp cổ đầu–thân**: `y_cut_0 = 1.5232 m`, `y_cut_slope = -0.10`, `mid_neck_seam = true`, `preserve_neck_flare = true`, `neck_color_ratio = [1.0218, 1.0506, 1.0461]`, bảo vệ cổ áo thun hồng `360°`.
- **Tập ảnh thật (`Real`)**: `thu-video-3d/Lạc/lac_3a/*.jpg` — **`36` ảnh** chụp ngoài trời ban đêm dưới đèn sân bê tông (`30` ảnh trong lưới chuẩn `1.0–5.0 m` + `6` ảnh ở `6.0 m`), gồm `6` góc `+0°, +45°, -45°, +90°, -90°, +180°`, co `INTER_AREA` về cạnh dài `640 px` (`f_phone = 569.3 px`, `d_off = +0.115 m`). Lưu ý ở `1.0 m` ảnh thật cắt sát phần đỉnh đầu/mặt do góc hẹp.
- **Tập ảnh mô phỏng (`Sim`)**: **`336` frame** (`640×480`, `FOV = 70°`, `SS = 2`) cho **11 nhân vật** (`lac`, `nhat_v2`, `patient_f02`, `patient_f08`, `patient_m02`, `patient_m05`, `patient_elder_f09`, `patient_elder_m03`, `patient_elder_m14`, `medical_doctor`, `medical_nurse`), gồm `330` frame chuẩn `1–5 m` + `6` frame ở `6.0 m` cho `lac`; kèm video showcase `450/450` frame (`15.0 s @ 30.0 fps`).
- **Stack Vision (`YOLOv26n` Baseline + Face + Re-ID)**:
  1. **Detector**: **`YOLOv26n Fine-tuned`** (`models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt`, `conf = 0.25`, lớp `patient`/`doctor`) đối chiếu **`YOLOv26n Pretrained`** (`yolo26n.pt`, `conf = 0.25`, lớp `person`).
  2. **Face**: `YuNet` (`score ≥ 0.6`) + `SFace` (`128-D`, ngưỡng `0.363`).
  3. **Body Re-ID**: `OSNet x0.25 MSMT17` (`512-D`).
- **Gallery 11 người**: Enroll tại `d = 2.0 m, v = +0°`.

---

## 2. Tóm tắt Kết quả Chính (`lac` trong Godot)

![Đường cong Sim-to-Real Gap theo khoảng cách cho YOLOv26n, SFace và OSNet của lac](./artifacts/lac_gap_curves_by_distance.png)

- **Chất lượng Hình học & Rigging đạt chuẩn sản xuất**: Toàn bộ `235,301` đỉnh thân và `9,813` đỉnh đầu không có tam giác suy biến (`0`), không có UV bằng 0 (`0`), không có `NaN` (`False`); **`0.0000 m`** bám sàn phẳng; tay áo vải hồng có nếp thật (`0.00%` lem vàng da), cánh tay trần chiếu ảnh thật nối liền hai bàn tay **5 ngón (`30` xương ngón)** cách đùi **`22.4 / 23.3 mm`** không xuyên cắt; khớp cổ đạt `neck_gap med = 4.072 mm`, không sọc tối sau gáy và không khuyết cổ áo.
- **Body Re-ID `OSNet` Sim↔Real đạt `100.0%` Rank-1 ở cả hai chiều**:
  - Trên tập chuẩn `1–5 m` với gallery 11 người, **`OSNet Rank-1 Sim→Real` đạt `100.0%`** (`Own 0.728` vs `Stranger 0.545`), **`OSNet Rank-1 Real→Sim` cũng đạt `100.0%`** (`Own 0.715` vs `Stranger 0.596`), `2-frame enroll` và góc nhìn sau lưng **`180°`** đều đạt **`100.0%`**, với **`FAR = 0.0%`**!
  - `OSNet Paired Cosine` đạt trung bình **`0.7088`** (`0.6976` với oracle box; `0.608–0.742` xuyên suốt `1–6 m`), phản ánh độ trung thực màu sắc & tỷ lệ trang phục (áo phông hồng nhạt + quần ống rộng xám nhạt) giữa twin `lac` và người thật.
- **Sim Perception & Face (`YuNet` + `SFace`)**: Trong Godot Sim (`1–5 m`), **`YOLOv26n Pretrained` đạt `100.0%`**, `YOLOv26n FT` đạt **`96.7%`**, **`YuNet` đạt `93.3%`** (`100.0%` ở `1–4 m`). Trên ảnh cặp cận mặt `2.0 m` (`v+0°, v+45°`), **`SFace Sim↔Real` đạt `0.51` và `0.49`** (vượt ngưỡng `0.363`), tại `1.0 m` đạt `Face Rank-1 S→R = 100.0%`, với **`FAR = 0.0%`**.
- **Tái xác nhận bottleneck `YOLOv26n Fine-tuned`**: Trên `lac_3a`, `YOLOv26n Pretrained` bắt **`96.7%`** ở `1–5 m` (**`97.2%`** ở `1–6 m`), trong khi `YOLOv26n Fine-tuned` chỉ đạt **`53.3%`** ở `1–5 m` (`44.4%` ở `1–6 m`), tụt về **`0.0%`** ở góc sau lưng `180°` và khoảng cách `6.0 m`.

---

## 3. Đánh giá Hình học 3D, Tay Áo, Cánh Tay, Tay 5 Ngón & Khớp Cổ

| Hạng mục / Metric | Ngưỡng / Mục tiêu | Kết quả `lac` | Trạng thái |
|---|---|---:|---|
| Đỉnh / Tam giác Đầu (`head`) | Sạch mặt ảnh thật, giữ kính, `0` zero-UV | **`9,813` verts / `17,714` tris** (`0` zero-UV) | PASS |
| Đỉnh / Tam giác Thân (`body`) | Watertight + tay áo thật + tay 5 ngón + giày | **`235,301` verts / `460,871` tris** | PASS |
| Atlas Texture (`head` / `body`) | Chống rò mipmap cổ / giữ 4K quần áo + cánh tay thật | **`4096×4096`** / **`4096×5120 px`** | PASS |
| Tam giác suy biến / `NaN` | `0` / `False` | **`0`** / **`False`** | PASS |
| Hệ xương bàn tay & giày | Đủ ngón tay + mũi chân | **`52` bones** (`30` Finger + `2` Toe0) | PASS |
| Chuẩn hóa trọng số skinning | `[1.0, 1.0]` | **`[0.9999, 1.0001]`** | PASS |
| Đối xứng L/R (`arm_sym` / `leg_sym`) | `≥ 0.70` / `≥ 0.80` | **`0.9426`** / **`0.8827`** | PASS |
| Khoảng hở ngón tay–đùi (`L / R`) | `≥ 12.0 mm` | **`22.4 mm / 23.3 mm`** | PASS |
| Độ bám sàn giày (`floor_offset_m`) | `≤ 0.015 m` | **`0.0000 m`** (chạm sàn phẳng) | PASS |
| Độ hở khớp cổ (`neck_gap med / p95`) | `≤ 5.0 mm` (med) | **`4.072 mm`** / `13.862 mm` | PASS |
| Tỉ lệ đồng bộ màu cổ (`neck_color_ratio`) | Quanh `1.00` | **`[1.0218, 1.0506, 1.0461]`** | PASS |
| Video showcase (`face_versions_preview`) | `450` frames (`15.0 s @ 30 fps`) | **`450 / 450`** (`1280×720`) | PASS |

---

## 4. Benchmark AI Sim↔Real trên Bộ Ảnh thật `lac_3a`

Tổng hợp chuẩn lưới **`1.0–5.0 m`** (`30` ảnh thật vs `330` frame Sim cho gallery 11 người) và mở rộng **`6.0 m`** (`36` ảnh thật vs `336` frame Sim):

| Metric (`11-way gallery`, `1–5 m`) | Kết quả `lac` | Trần / Đối chứng |
|---|---:|---:|
| `YOLOv26n Fine-tuned` Recall (Sim / Real) | **`96.7%`** / `53.3%` | `YOLOv26n Pretrained`: **`100.0% / 96.7%`** |
| `YOLOv26n Pretrained` Recall (`1–6 m` Real / Sim) | **`97.2%`** / **`100.0%`** | `YOLO FT` (`1–6 m` Real / Sim): `44.4%` / `97.2%` |
| `YuNet` Frontal Face Recall (Sim / Real via FT) | **`93.3%`** / `60.0%` | Ảnh `1 m` thật bị cắt đầu & mặt nhỏ từ `4 m+` |
| `SFace` Paired Cos (`1–5 m` mean) | **`0.3334`** (`2.0 m v0/+45°`: **`0.51 / 0.49`**) | Trần Real→Real (`2 m` ref): `0.2382` (gap `-0.1471`) |
| `SFace` Rank-1 `Sim→Real` (`1–3 m` / `1–5 m`) | **`42.9%`** (`1 m: 100%`) / `33.3%` | Hạn chế ở `3–4 m` (`face ≤ 20 px`, đêm ngoài trời) |
| `SFace` Rank-1 `Real→Sim` (`1–3 m` / `1–5 m`) | **`50.0%`** (`1 m: 66.7%`) / `30.8%` | — |
| `OSNet` Paired Cos (`1–5 m`, std / oracle) | **`0.7088` / `0.6976`** | Trần Real→Real (`2 m` ref): **`0.8241`** (gap `+0.1133`) |
| `OSNet` Rank-1 `Sim→Real` (`1–5 m`, `1f / 2f`) | **`100.0% / 100.0%`** | `Own 0.728` vs `Stranger 0.545` |
| `OSNet` Rank-1 `Real→Sim` (`1–5 m`) | **`100.0%`** | `Own 0.715` vs `Stranger 0.596` |
| `OSNet` góc sau `180°` (`1f / 2f`) | **`100.0% / 100.0%`** | Góc sau `180°` ổn định hoàn toàn |
| `FAR` người lạ (Mặt / Thân) | **`0.0%` / `0.0%`** | Ngưỡng `FAR 1%`: `0.6154` (Real) / `0.7223` (Sim) |

### 4.1. Heatmaps Cosine Similarity (`YOLOv26n` / `SFace` / `OSNet`)

![Heatmap YOLOv26n, SFace và OSNet Sim-to-Real cho lac](./artifacts/lac_sim2real_heatmaps.png)

Panel 1 chỉ rõ `YOLOv26n Fine-tuned` mất hoàn toàn box ở toàn bộ góc sau lưng **`180°`** (`0.00` ở mọi cự ly `1–6 m`) và ở **`5–6 m`** (ngoại trừ `5 m +45°`), trong khi `YOLOv26n Pretrained` đạt `0.63–0.92` hầu khắp bảng (`97.2%`). Panel 2 xác nhận `SFace Sim↔Real` đạt **`0.40–0.51`** ở `1.0–2.0 m` (`v+0°, v+45°`), giảm tự nhiên khi cự ly ra xa (`15–20 px`). Panel 3 cho thấy `OSNet Oracle Paired Cos` duy trì độ tương đồng cao **`0.65–0.81`** trải rộng `1–5 m` (và `0.60–0.72` tại `6 m`, trừ ô `6 m -90°`).

### 4.2. Phân rã theo Khoảng cách (`1.0–6.0 m`) & Góc nhìn (`v+0..v+180`)

![Lưới đối chiếu Real vs Sim tại khoảng cách 2.0m qua 6 góc nhìn cho lac](./artifacts/lac_real_vs_sim_grid_2m.png)

| Khoảng cách | `YOLOv26n FT` (Real / Sim) | `YOLOv26n Pre` (Real / Sim) | `YuNet` (Real / Sim) | `SFace Sim→Real` | `OSNet Oracle Cos` | `OSNet S→R / R→S` |
|---|---:|---:|---:|---:|---:|---:|
| `1.0 m` (`n=6`) | `50.0% / 83.3%` | **`100.0% / 100.0%`** | `33.3% / 100.0%` | **`0.447`** | `0.659` | **`100.0% / 100.0%`** |
| `2.0 m` (`n=6`) | `83.3% / 100.0%` | **`100.0% / 100.0%`** | **`100.0% / 100.0%`** | **`0.380`** (`v0:+0.51`) | **`0.742`** | **`100.0% / 100.0%`** |
| `3.0 m` (`n=6`) | `66.7% / 100.0%` | **`100.0% / 100.0%`** | **`100.0% / 100.0%`** | `0.247` | **`0.720`** | **`100.0% / 100.0%`** |
| `4.0 m` (`n=6`) | `50.0% / 100.0%` | `83.3% / 100.0%` | `66.7% / 100.0%` | `0.280` | **`0.704`** | **`100.0% / 100.0%`** |
| `5.0 m` (`n=6`) | `16.7% / 100.0%` | **`100.0% / 100.0%`** | `0.0% / 66.7%` | — | `0.663` | **`100.0% / 100.0%`** |
| `6.0 m` (`n=6`) | `0.0% / 100.0%` | **`100.0% / 100.0%`** | `0.0% / 0.0%` | — | `0.608` | `— / 100.0%` |

| Góc nhìn (`1–5 m`) | `YOLOv26n FT` (Real / Sim) | `YOLOv26n Pre` (Real) | `OSNet Oracle Paired Cos` | `OSNet S→R / R→S` |
|---|---:|---:|---:|---:|
| `v+0` | `80.0% / 100.0%` | **`100.0%`** | **`0.689`** | **`100.0% / 100.0%`** |
| `v+45` | **`100.0% / 100.0%`** | **`100.0%`** | **`0.733`** | **`100.0% / 100.0%`** |
| `v-45` | `60.0% / 100.0%` | **`100.0%`** | **`0.707`** | **`100.0% / 100.0%`** |
| `v+90` | `40.0% / 100.0%` | `80.0%` | `0.627` | **`100.0% / 100.0%`** |
| `v-90` | `40.0% / 100.0%` | **`100.0%`** | `0.687` | **`100.0% / 100.0%`** |
| `v+180` | `0.0% / 80.0%` | **`100.0%`** | **`0.728`** | `— / 100.0%` |

---

## 5. Nhật ký Tối ưu hóa (`lac_2a` Raw → `lac` Final)

1. **Dựng lại Đầu Photoreal 4K từ Ảnh thật (`build_lac_head_photoreal.py`)**: Bỏ biến dạng TU làm méo mắt/khuôn mặt; chiếu trực tiếp 10 frame sắc nét nhất từ `lac_head/frames/` (`EAR ≥ 0.23`, `solvePnP EPNP+ITERATIVE`), đồng bộ CIELAB giữ mắt/môi/lông mày sắc nét và cặp kính râm trên tóc, đồng thời bo gọn u phồng chỏm tóc sau gáy do quét đêm (`w_back`, `w_upper_back`, `r_lat_hair`, `w_top` + Taubin 12 vòng).
2. **Sửa triệt để cổ & viền cổ áo thun hồng (`360°`)**: Cấp **dải UV riêng không suy biến** (`min_ext_uv_area = 2.26e-05`, `0` zero-UV tris) cho 6 vòng cổ đùn ở hàng `3856..4064`, đệm EDT toàn phần xóa sạch pixel đen chống rò mipmap, đồng bộ `C1` qua vòng nối `bot_lp`, và giới hạn vùng shrink-wrap cổ trên thân (`r < 0.082 m`, loại trừ `is_pink_collar`) giữ nguyên cổ tròn áo hồng liền mạch không khuyết góc.
3. **Thay tay áo ống tổng hợp bằng Tay áo Vải thật + Khâu cân nếp (`build_lac_clean.py`)**: Gỡ bỏ `slv_outer`/`slv_socket` gây rách/vết xám ở gấu tay áo; giữ tay áo quét thật từ 97 góc ảnh (`mv_cov = 98.4%`), cân phẳng nhẹ gấu tay áo ở `1.182 m`, thụt nhẹ mặt trong quanh bắp tay (`24 mm`), lọc shadow/da ở mép gấu áo (`0.00%` lem vàng da) và khoá trọng số `92%` (`0.85 UpperArm + 0.15 Clavicle`) sau bước làm mượt để khi Walk không lòi bắp tay.
4. **Cánh tay trần Chiếu ảnh thật Đa góc + Bàn tay 5 ngón liền mạch**: Chiếu trực tiếp ảnh thật từ `lac_body/frames/` lên UV tile của tay (`L: 95.0%`, `R: 96.7%`), đưa đường nối UV vào mặt trong hướng thân cho cả 2 tay (xóa vệt dọc ở `270°`), ghép bàn tay hi-poly 5 ngón đã strip flange cổ tay (`777 tris`, `30` xương ngón, cách đùi `22.4 / 23.3 mm`).
5. **Quần nỉ ống rộng thẳng đứng & Giày Sneaker**: Giữ trục dọc `sagittal Z` của Rocketbox trên `Thigh/Calf/Foot` triệt tiêu phồng gối `Idle`, thay phần chân quét dép bằng giày sneaker tối màu bám sàn `0.0000 m` có khớp `Toe0`.

---

## 6. Phân tích Lỗi (Error Analysis) & Khuyến nghị

![Đối chiếu lỗi bỏ sót của YOLOv26n Fine-tuned so với Pretrained trên ảnh thật lac_3a](./artifacts/lac_yolo26_ft_vs_pre_diagnosis.png)

1. **`YOLOv26n Fine-tuned` bỏ sót `20/36` (`55.6%`) ảnh thật — tập trung ở góc sau `180°`, cự ly xa `5–6 m` và ảnh `1 m` cắt đầu**:
   - Trên hầu hết các ảnh bị miss (`lac_d1.0_v+180`, `lac_d2.0_v+180`, `lac_d3.0_v+180`, `lac_d3.0_v-90`, `lac_d5.0_v+180`), `YOLOv26n Pretrained` vẫn nhận dạng người chính xác ở mức **`0.70–0.92`** (`97.2%` toàn tập `1–6 m`), trong khi `YOLO FT` trả về `NO BOX` (`0.0%` tại `180°` và `6.0 m`). Ở `1.0 m`, khung hình dọc cắt mất đỉnh đầu càng làm detector fine-tuned mất đặc trưng đầu–vai.
   - *Khuyến nghị*: Bổ sung class `person` / replay dữ liệu toàn thân nhìn từ phía sau (`180°`), tầm xa `5–6 m` và ảnh cắt nửa thân cận `1 m` khi fine-tune detector bệnh viện; hoặc dùng detector có độ phủ cao tương đương `YOLOv26n Pretrained`.
2. **Độ phân giải khuôn mặt `SFace` trên ảnh chụp đêm tầm `3–6 m` (`12–20 px`)**:
   - Tại `2.0 m` (`v+0°, v+45°`), `SFace Sim↔Real` đạt **`0.51` và `0.49`** vượt chuẩn `0.363`, nhưng ở `2.0 m v-45°` đèn sân chiếu chếch tạo bóng nửa mặt (`0.13`) và từ `3.0 m` trở đi mặt chỉ còn `15–20 px` trên ảnh `640 px`.
   - *Khuyến nghị*: Kết hợp **Face (`1–2 m`) + Body Re-ID `OSNet` (`1–6 m`, đạt `100.0%` Rank-1 ở cả Sim→Real & Real→Sim)** trong pipeline theo dõi đa tầng của robot.

---

## 7. Danh mục Biểu đồ, Dữ liệu & Bằng chứng

- **Biểu đồ báo cáo (`docs/experiments/benchmarks/lac/artifacts/`)**:
  - [lac_sim2real_heatmaps.png](./artifacts/lac_sim2real_heatmaps.png) — Heatmap `YOLOv26n FT vs Pretrained`, `SFace` & `OSNet` (`1–6 m × 6 góc`).
  - [lac_gap_curves_by_distance.png](./artifacts/lac_gap_curves_by_distance.png) — Đường cong Gap theo khoảng cách `1–6 m`.
  - [lac_real_vs_sim_grid_2m.png](./artifacts/lac_real_vs_sim_grid_2m.png) — Lưới đối chiếu `2×6` Real vs Sim ở `2.0 m`.
  - [lac_yolo26_ft_vs_pre_diagnosis.png](./artifacts/lac_yolo26_ft_vs_pre_diagnosis.png) — Đối chiếu lỗi `YOLOv26n Fine-tuned` vs `Pretrained`.
- **Dữ liệu thô**: [metrics.json](./metrics.json) · [per_frame_results.csv](./per_frame_results.csv).
- **Preview & Video Showcase**: [lac_preview.png](../../../../face_versions_preview/lac_preview.png) · [lac_3d_godot.mp4](../../../../face_versions_preview/lac_3d_godot.mp4) (`450/450` frames, `15.0 s @ 30 fps`).
