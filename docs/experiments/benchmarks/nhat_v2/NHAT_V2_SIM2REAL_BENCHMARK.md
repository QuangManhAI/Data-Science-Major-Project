# Benchmark Sim-to-Real — Digital Twin `Nhat v2` (`nhat_v2`, Tay 5 Ngón & Giày Sneaker trong Godot)

- **Motivation/Background**: Xác thực toàn diện chất lượng hình học 3D, hệ xương tay 5 ngón (`30` xương ngón) và giày thể thao (`Toe0`), độ khít khớp cổ, atlas texture `4096×5120`, cũng như khả năng nhận diện Sim↔Real của NPC digital twin **Nhật v2 (`nhat_v2`)** (áo khoác đen Puma/BMW hai dải xám tay áo, quần dài đen sọc xanh, kính cận) trước khi đóng gói bàn giao cho đồng đội.
- **Purpose**: Tổng hợp đầy đủ kết quả benchmark 2 tầng giữa ảnh người thật (`thu-video-3d/Nhật/nhat_3a`) và mô phỏng Godot (`nhat_v2` + `10` NPC đối chứng = gallery 11 người) trên cùng baseline **`YOLOv26n` (`Pretrained` vs `Fine-tuned`) + `YuNet` + `SFace` + `OSNet x0.25`**, kèm phân tích sai số (`nighttime outdoor vs bright indoor`, `YOLOv26n FT overfit`) và khuyến nghị vận hành.
- **Overview Pipeline**:
  - **Tầng 2 (Hình học, Rigging & Texture)**: Kiểm định trực tiếp mesh đầu/thân `nhat_v2`, khớp cổ `NpcFace`, cân bằng tay/chân, độ hở ngón tay–đùi, độ bám sàn giày `0.0000 m` và video showcase `450/450` khung hình (`15.0 s`).
  - **Tầng 1 (AI Vision Sim↔Real)**: Chạy đánh giá `57` ảnh thật (`46` ảnh trong lưới chuẩn `1–5 m` + `11` ảnh ở `6.0 m`) đối chiếu `336` frame Godot (`330` frame `1–5 m` cho `11` nhân vật + `6` frame `6.0 m` cho `nhat_v2`).
- **Detailed Plan**: §1 Cấu hình Thí nghiệm & Tích hợp Godot; §2 Tóm tắt Kết quả Chính; §3 Đánh giá Hình học 3D, Tay 5 Ngón, Giày Sneaker & Khớp cổ; §4 Benchmark AI Sim↔Real trên Bộ Ảnh thật `nhat_3a`; §5 Nhật ký Tối ưu hóa (`nhat_2a` Raw → `nhat_v2` Final); §6 Phân tích Lỗi & Khuyến nghị; §7 Danh mục Biểu đồ, Dữ liệu & Gói Bàn giao Teammate.
- **References**: [run_benchmark_nhat_v2.py](../../../../data/scans/nhat_v2_eval/run_benchmark_nhat_v2.py), [capture_benchmark_nhat_v2.gd](../../../../data/scans/nhat_v2_eval/capture_benchmark_nhat_v2.gd), [metrics.json](./metrics.json), [per_frame_results.csv](./per_frame_results.csv), [build_nhat_v2_clean.py](../../../../data/scans/nhat_v2_eval/build_nhat_v2_clean.py).
- **Created**: 2026-12-11T02:05:00+07:00
- **Last Updated**: 2026-12-11T02:05:00+07:00

[STATUS: COMPLETED]

---

## Mục lục

- [1. Cấu hình Thí nghiệm & Tích hợp Godot](#1-cấu-hình-thí-nghiệm--tích-hợp-godot)
- [2. Tóm tắt Kết quả Chính (`nhat_v2` trong Godot)](#2-tóm-tắt-kết-quả-chính-nhat_v2-trong-godot)
- [3. Đánh giá Hình học 3D, Tay 5 Ngón, Giày Sneaker & Khớp cổ](#3-đánh-giá-hình-học-3d-tay-5-ngón-giày-sneaker--khớp-cổ)
- [4. Benchmark AI Sim↔Real trên Bộ Ảnh thật `nhat_3a`](#4-benchmark-ai-simreal-trên-bộ-ảnh-thật-nhat_3a)
  - [4.1. Heatmaps Cosine Similarity (`YOLOv26n` / `SFace` / `OSNet`)](#41-heatmaps-cosine-similarity-yolov26n--sface--osnet)
  - [4.2. Phân rã theo Khoảng cách (`1.0–6.0 m`) & Góc nhìn (`v+0..v+180`)](#42-phân-rã-theo-khoảng-cách-1060-m--góc-nhìn-v0v180)
- [5. Nhật ký Tối ưu hóa (`nhat_2a` Raw → `nhat_v2` Final)](#5-nhật-ký-tối-ưu-hóa-nhat_2a-raw--nhat_v2-final)
- [6. Phân tích Lỗi (Error Analysis) & Khuyến nghị](#6-phân-tích-lỗi-error-analysis--khuyến-nghị)
- [7. Danh mục Biểu đồ, Dữ liệu & Bằng chứng](#7-danh-mục-biểu-đồ-dữ-liệu--bằng-chứng)

---

## 1. Cấu hình Thí nghiệm & Tích hợp Godot

- **Digital Twin `nhat_v2` trong Godot**:
  - **Đầu quét** (`sim_vision/godot/assets/textures/npc_heads_scan/nhat_v2.{json,png}`): dựng bằng [refine_nhat_v2_head.py](../../../../data/scans/nhat_v2_eval/refine_nhat_v2_head.py) — `27,349` vertices, `53,954` triangles, `eye_dist = 75.62 mm`, texture `2048×2048`, giữ sắc nét gọng kính OC, nhãn cầu 3D và làm mượt `388` đỉnh vành cổ đùn.
  - **Thân quét + Tay 5 ngón + Giày Sneaker** (`sim_vision/godot/assets/textures/npc_bodies_scan/nhat_v2.{json,png}`): dựng bằng [build_nhat_v2_clean.py](../../../../data/scans/nhat_v2_eval/build_nhat_v2_clean.py) từ `nhat_2a.mp4` (`210/221` pose) kết hợp ghép bàn tay hi-poly 5 ngón & giày sneaker tối màu từ Rocketbox `human_m06` — **`218,194` vertices**, **`319,816` triangles**, **`52` bones** (`30` xương ngón tay `Finger0..4`, `2` xương mũi giày `Toe0`), atlas **`4096×5120`**, chiều cao đo `1.8329 m`.
  - **Khớp cổ đầu–thân**: `y_cut_0 = 1.5288 m`, `y_cut_slope = -0.14`, `mid_neck_seam = true`, `preserve_neck_flare = true`, `neck_color_ratio = [1.092, 1.092, 1.0695]`.
- **Tập ảnh thật (`Real`)**: `thu-video-3d/Nhật/nhat_3a/*.jpg` — **57 ảnh** chụp ngoài trời ban đêm dưới đèn sân bê tông (`46` ảnh trong lưới chuẩn `1.0–5.0 m` + `11` ảnh ở `6.0 m`), gồm `6` góc `+0°, +45°, -45°, +90°, -90°, +180°`, co `INTER_AREA` về cạnh dài `640 px` (`f_phone = 1292.3 px`, `d_off = -0.50 m`).
- **Tập ảnh mô phỏng (`Sim`)**: `336` frame (`640×480`, `FOV = 70°`, `SS = 2`) cho **11 nhân vật** (`nhat_v2`, `ha_v2`, `patient_f02`, `patient_f08`, `patient_m02`, `patient_m05`, `patient_elder_f09`, `patient_elder_m03`, `patient_elder_m14`, `medical_doctor`, `medical_nurse`), gồm `330` frame chuẩn `1–5 m` + `6` frame ở `6.0 m` cho `nhat_v2`; kèm video showcase `450/450` frame (`15.0 s @ 30.0 fps`).
- **Stack Vision (`YOLOv26n` Baseline + Face + Re-ID)**:
  1. **Detector**: **`YOLOv26n Fine-tuned`** (`models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt`, `conf = 0.25`, lớp `patient`/`doctor`) đối chiếu **`YOLOv26n Pretrained`** (`yolo26n.pt`, `conf = 0.25`, lớp `person`).
  2. **Face**: `YuNet` (`score ≥ 0.6`) + `SFace` (`128-D`, ngưỡng `0.363`).
  3. **Body Re-ID**: `OSNet x0.25 MSMT17` (`512-D`).
- **Gallery 11 người**: Enroll tại `d = 2.0 m, v = +0°`. Lưu ý **không** đưa `human_m06` (`nhat` v1) làm người lạ để tránh tự đánh nhầm cùng danh tính.

---

## 2. Tóm tắt Kết quả Chính (`nhat_v2` trong Godot)

![Đường cong Sim-to-Real Gap theo khoảng cách cho YOLOv26n, SFace và OSNet của nhat_v2](./artifacts/nhat_v2_gap_curves_by_distance.png)

- **Chất lượng Hình học & Rigging đạt chuẩn sản xuất**: Toàn bộ `218,194` đỉnh và `319,816` tam giác không có tam giác suy biến (`0`) hay `NaN`; **`0.0000 m`** bám sàn phẳng; cả 2 bàn tay có đủ **5 ngón linh hoạt (`30` xương ngón)** cách đùi **`52.5 / 53.8 mm`** không xuyên cắt; khớp cổ đạt `neck_gap med = 3.555 mm`.
- **Sim Perception ổn định tuyệt đối**: Trong Godot Sim (`1–5 m`), **`YOLOv26n Pretrained` đạt `100.0%`**, **`YuNet` đạt `100.0%`** (giữ `100.0%` tới tận `6.0 m`), **`SFace Sim→Real` tại `2.0 m ±45°` đạt `0.60–0.63` (mean `0.614`, vượt xa ngưỡng `0.363`)** và **`FAR = 0.0%`** ở cả Face lẫn Body.
- **Body Re-ID `Sim→Real` (`OSNet`) vượt trội chiều ngược lại**: Khi enroll từ **Godot Sim**, `OSNet Rank-1 Sim→Real` đạt **`60.0%`** (đạt **`100.0%`** tại `3.0 m`, `6.0 m`, `+45°`, `-90°`) với **`FAR = 0.0%`**. Chiều `Real→Sim` (`0.0%`) bị suy giảm mạnh do tập `nhat_3a` chụp **ngoài trời ban đêm** dưới ánh đèn chiếu ngược (`21.7%` YOLO FT recall), tạo khác biệt ánh sáng lớn so với hành lang bệnh viện sáng trong Godot.
- **Tái xác nhận bottleneck `YOLOv26n Fine-tuned`**: `YOLOv26n Pretrained` đạt **`100.0%`** trên `1–5 m` Real (`98.2%` ở `1–6 m`) và `100.0%` Sim, trong khi `YOLOv26n Fine-tuned` chỉ đạt **`21.7%` (`10/46`)** trên Real (`19.3%` ở `1–6 m`), thường bỏ sót box hoặc nhận nhầm quần đen thành `wheelchair`.

---

## 3. Đánh giá Hình học 3D, Tay 5 Ngón, Giày Sneaker & Khớp cổ

| Hạng mục / Metric | Ngưỡng / Mục tiêu | Kết quả `nhat_v2` | Trạng thái |
|---|---|---:|---|
| Đỉnh / Tam giác Đầu (`head`) | Sạch mặt, giữ kính | **`27,349` verts / `53,954` tris** | PASS |
| Đỉnh / Tam giác Thân (`body`) | Watertight + phụ kiện | **`218,194` verts / `319,816` tris** | PASS |
| Atlas Texture (`body_tex_size`) | Giữ 4K áo + UV tay/giày | **`4096 × 5120 px`** (không lem viền) | PASS |
| Tam giác suy biến / `NaN` | `0` / `False` | **`0`** / **`False`** | PASS |
| Hệ xương bàn tay & giày | Đủ ngón tay + mũi chân | **`52` bones** (`30` Finger + `2` Toe0) | PASS |
| Chuẩn hóa trọng số skinning | `[1.0, 1.0]` | **`[0.9999, 1.0001]`** | PASS |
| Đối xứng L/R (`arm_sym` / `leg_sym`) | `≥ 0.70` / `≥ 0.80` | **`0.9075`** / **`0.9897`** | PASS |
| Khoảng hở ngón tay–đùi (`L / R`) | `≥ 12.0 mm` | **`52.5 mm / 53.8 mm`** | PASS |
| Độ bám sàn giày (`floor_offset_m`) | `≤ 0.015 m` | **`0.0000 m`** (chạm sàn phẳng) | PASS |
| Độ hở khớp cổ (`neck_gap med / p95`) | `≤ 5.0 mm` (med) | **`3.555 mm`** / `9.887 mm` | PASS |
| Tỉ lệ đồng bộ màu cổ (`neck_color_ratio`) | Quanh `1.00` | **`[1.092, 1.092, 1.0695]`** | PASS |
| Video showcase (`face_versions_preview`) | `450` frames (`15.0 s @ 30 fps`) | **`450 / 450`** (`1280×720`) | PASS |

---

## 4. Benchmark AI Sim↔Real trên Bộ Ảnh thật `nhat_3a`

Tổng hợp chuẩn lưới **`1.0–5.0 m`** (`46` ảnh thật vs `330` frame Sim cho gallery 11 người) và mở rộng **`6.0 m`**:

| Metric (`11-way gallery`, `1–5 m`) | Kết quả `nhat_v2` | Trần `Real↔Real` / Đối chứng |
|---|---:|---:|
| `YOLOv26n Fine-tuned` Recall (Sim / Real) | **`93.3%`** / `21.7%` | `YOLOv26n Pretrained`: **`100.0% / 100.0%`** |
| `YOLOv26n Pretrained` Recall (`1–6 m` Real / Sim) | **`98.2%`** / **`100.0%`** | `YOLO FT` (`1–6 m` Real): `19.3%` |
| `YuNet` Frontal Face Recall (Sim / Real via FT) | **`100.0%`** / `25.0%` | Thiếu box từ `YOLO FT` trên ảnh tối |
| `SFace` Paired Cos (`1–5 m` mean) | **`0.3167`** (`2.0 m`: **`0.614`**) | Trần Real↔Real: `0.3579` (ảnh tối/lệch) |
| `SFace` Rank-1 `Sim→Real` (`1–3 m` / `1–5 m`) | `20.0%` / `20.0%` | Giới hạn bởi số mẫu `YuNet` qua `YOLO FT` |
| `SFace` Rank-1 `Real→Sim` (`1–3 m` / `1–5 m`) | **`50.0%`** / `42.9%` | — |
| `OSNet` Paired Cos (`1–5 m`, std / oracle) | **`0.4623` / `0.4760`** | Trần **`0.6838`** (gap `+0.0571`) |
| `OSNet` Rank-1 `Sim→Real` (`1–5 m`, `1f / 2f`) | **`60.0%` / `60.0%`** | `Own 0.494` vs `Stranger 0.478` |
| `OSNet` Rank-1 `Real→Sim` (`1–5 m`) | `0.0%` | `Own 0.363` vs `Stranger 0.614` (tối→sáng) |
| `FAR` người lạ (Mặt / Thân) | **`0.0%` / `0.0%`** | Ngưỡng `FAR 1%`: `0.4419` (Real) / `0.6059` (Sim) |

### 4.1. Heatmaps Cosine Similarity (`YOLOv26n` / `SFace` / `OSNet`)

![Heatmap YOLOv26n, SFace và OSNet Sim-to-Real cho nhat_v2](./artifacts/nhat_v2_sim2real_heatmaps.png)

Panel 1 cho thấy rõ chênh lệch giữa `YOLOv26n Fine-tuned` (hầu hết `0.00` ở `1 m`, `4–6 m`, `±90°`, `180°`) và `YOLOv26n Pretrained` (`0.61–0.92` hầu khắp bảng). Panel 2 xác nhận `SFace Sim↔Real` đạt **`0.60–0.63`** tại `2.0 m ±45°` vượt chuẩn `0.363`. Panel 3 cho thấy `OSNet Oracle Paired Cos` ổn định ở **`0.45–0.60`** từ `1 m` đến tận `6 m` khi dùng box chuẩn.

### 4.2. Phân rã theo Khoảng cách (`1.0–6.0 m`) & Góc nhìn (`v+0..v+180`)

![Lưới đối chiếu Real vs Sim tại khoảng cách 2.0m qua 6 góc nhìn cho nhat_v2](./artifacts/nhat_v2_real_vs_sim_grid_2m.png)

| Khoảng cách | `YOLOv26n FT` (Real / Sim) | `YOLOv26n Pre` (Real / Sim) | `YuNet` (Real / Sim) | `SFace Sim→Real` | `OSNet Oracle Cos` | `OSNet S→R Rank-1` |
|---|---:|---:|---:|---:|---:|---:|
| `1.0 m` (`n=9`) | `11.1% / 66.7%` | **`100.0% / 100.0%`** | `0.0% / 100.0%` | — | `0.454` | `0.0%` |
| `2.0 m` (`n=11`) | `36.4% / 100.0%` | **`100.0% / 100.0%`** | `40.0% / 100.0%` | **`0.614`** | **`0.550`** | `66.7%` |
| `3.0 m` (`n=9`) | `44.4% / 100.0%` | **`100.0% / 100.0%`** | `75.0% / 100.0%` | `0.150` | `0.489` | **`100.0%`** |
| `4.0 m` (`n=8`) | `0.0% / 100.0%` | **`100.0% / 100.0%`** | `0.0% / 100.0%` | — | `0.410` | — |
| `5.0 m` (`n=9`) | `11.1% / 100.0%` | **`100.0% / 100.0%`** | `0.0% / 100.0%` | — | `0.464` | `0.0%` |
| `6.0 m` (`n=11`) | `9.1% / 100.0%` | **`90.9% / 100.0%`** | `0.0% / 100.0%` | — | `0.493` | **`100.0%`** |

| Góc nhìn (`1–5 m`) | `YOLOv26n FT` (Real / Sim) | `YOLOv26n Pre` (Real) | `OSNet Oracle Paired Cos` | `OSNet S→R Rank-1` |
|---|---:|---:|---:|---:|
| `v+0` | `30.0% / 100.0%` | **`100.0%`** | **`0.498`** | `66.7%` |
| `v+45` | `20.0% / 100.0%` | **`100.0%`** | `0.476` | **`100.0%`** |
| `v-45` | `60.0% / 100.0%` | **`100.0%`** | **`0.494`** | `66.7%` |
| `v+90` | `12.5% / 100.0%` | **`100.0%`** | **`0.493`** | `0.0%` |
| `v-90` | `16.7% / 80.0%` | **`100.0%`** | `0.428` | **`100.0%`** |
| `v+180` | `8.3% / 80.0%` | **`100.0%`** | `0.459` | `0.0%` |

---

## 5. Nhật ký Tối ưu hóa (`nhat_2a` Raw → `nhat_v2` Final)

1. **Làm sạch vùng đầu & khớp cổ đùn (`refine_nhat_v2_head.py`)**: Bỏ trùng lặp `proj_img`, khử viền đen mắt/môi bằng EDT-padding, bảo vệ gọng kính (`d_eye < 6.8 mm`), làm mượt Taubin `6` vòng quanh cổ đùn (`388` đỉnh) và lấy màu cổ từ má dưới đủ sáng (percentile 72).
2. **Sửa đứt dải xám tay áo & tẩy lem da cổ tay (`build_nhat_v2_clean.py`)**: Sửa ngưỡng `on_arm_c` từ `1.24 m` về `armpit_rem + 0.010` giúp dải xám khuỷu tay liên tục 100%, giữ sắc nét logo Puma/BMW/`M`, đồng thời tẩy sạch `2,083` texel màu da ở mép cổ tay áo.
3. **Ghép bàn tay 5 ngón thực thụ từ Rocketbox `human_m06`**: Cắt sạch phần tay đúc bệt ở cổ tay (`0.805 / 0.800 m`), ghép 2 bàn tay có đủ **30 xương ngón** lọt sâu vào trong cổ tay áo (`thigh_clear = 52.5 / 53.8 mm`), tách riêng mask UV tay/giày để không lẹm đen đầu ngón tay, xóa vòng tay nâu và cân màu CIELAB theo da mặt Nhật.
4. **Thay chân bệt/lỗi bậc 90° bằng giày Sneaker tối màu**: Gỡ bỏ `heel_flare_cut`, cắt gọn gấu quần ở `0.084 m` giữ nguyên sọc xanh, ghép giày sneaker đen chạm sàn `0.0000 m` có tất đen ẩn trong ống quần và khớp `Toe0` gập tự nhiên khi đi.
5. **Khớp cổ 360° không tai vuông**: Đưa mặt cắt cổ về `y_cut_0 = 1.5288 m`, `slope = -0.14`, ép tròn 14 mm mép cổ áo khớp đường bao `neck_pts`, loại bỏ hoàn toàn hai tai vuông ở góc cổ chữ V.

---

## 6. Phân tích Lỗi (Error Analysis) & Khuyến nghị

![Đối chiếu lỗi bỏ sót của YOLOv26n Fine-tuned so với Pretrained trên ảnh thật nhat_3a](./artifacts/nhat_v2_yolo26_ft_vs_pre_diagnosis.png)

1. **Bỏ sót do `YOLOv26n Fine-tuned` trên ảnh ban đêm mặc đồ đen (`21.7%` Real vs `100.0%` Pretrained)**:
   - Trên `46/57` ảnh thật bị miss, `YOLOv26n Pretrained` vẫn bắt chính xác tới `0.82–0.92`, còn bản fine-tune hoặc không xuất box hoặc nhận nhầm quần đen thành **`wheelchair` (`0.27–0.54`)**; ở `1.0 m`, góc máy hẹp cắt mất phần đầu càng làm YOLO FT hụt (`11.1%` Real, `66.7%` Sim).
   - *Khuyến nghị*: Khi deploy/evaluate thực tế, dùng detector có replay class `person` (hoặc fine-tune bổ sung ảnh ban đêm/đồ tối/cắt đầu `1.0 m`).
2. **Bất đối xứng ánh sáng Real (đêm ngoài trời) vs Sim (hành lang bệnh viện sáng)**:
   - Tập `nhat_3a` được chụp ban đêm ngoài sân với đèn pha chiếu từ một bên, khiến `OSNet Real→Sim = 0.0%` (`Own 0.363 < patient_elder_f09 0.614`), trong khi **`OSNet Sim→Real = 60.0%` (`FAR = 0.0%`)**.
   - *Khuyến nghị*: Khi quay/chụp tập thật đối chứng cho twin `nhat_v2`, nên chụp thêm trong hành lang sáng đồng nhất để đo trần `SFace`/`OSNet` chuẩn xác hơn; trong hệ thống robot, ưu tiên **enroll từ Godot Sim hoặc đa góc**.

---

## 7. Danh mục Biểu đồ, Dữ liệu & Bằng chứng

- **Biểu đồ báo cáo (`docs/experiments/benchmarks/nhat_v2/artifacts/`)**:
  - [nhat_v2_sim2real_heatmaps.png](./artifacts/nhat_v2_sim2real_heatmaps.png) — Heatmap `YOLOv26n FT vs Pretrained`, `SFace` & `OSNet` (`1–6 m × 6 góc`).
  - [nhat_v2_gap_curves_by_distance.png](./artifacts/nhat_v2_gap_curves_by_distance.png) — Đường cong Gap theo khoảng cách `1–6 m`.
  - [nhat_v2_real_vs_sim_grid_2m.png](./artifacts/nhat_v2_real_vs_sim_grid_2m.png) — Lưới đối chiếu `2×6` Real vs Sim ở `2.0 m`.
  - [nhat_v2_yolo26_ft_vs_pre_diagnosis.png](./artifacts/nhat_v2_yolo26_ft_vs_pre_diagnosis.png) — Đối chiếu lỗi `YOLOv26n Fine-tuned` vs `Pretrained`.
- **Dữ liệu thô**: [metrics.json](./metrics.json) · [per_frame_results.csv](./per_frame_results.csv).
- **Preview & Video Showcase**: [nhat_v2_preview.png](../../../../face_versions_preview/nhat_v2_preview.png) · [nhat_v2_3d_godot.mp4](../../../../face_versions_preview/nhat_v2_3d_godot.mp4) (`450/450` frames, `15.0 s @ 30 fps`).
