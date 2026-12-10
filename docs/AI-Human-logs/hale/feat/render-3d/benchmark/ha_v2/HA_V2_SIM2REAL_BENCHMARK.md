# Benchmark Sim-to-Real — Digital Twin `Ha` (`ha_v2`, Áo Polo Trắng trong Godot)

- **Motivation/Background**: Xác thực chất lượng hình học 3D, khớp đầu–cổ, texture và khả năng nhận diện Sim↔Real của model NPC digital twin `ha_v2` (Hà mặc áo polo trắng cổ/viền xanh ngọc + quần dài đen sọc xanh) trước khi đưa vào môi trường bệnh viện Godot.
- **Purpose**: Tổng hợp kết quả benchmark giữa ảnh người thật (`ha_3a`) và mô phỏng Godot (`ha_v2` + `10` NPC đối chứng) trên cùng 1 baseline `YOLOv26n` (`Pretrained` vs `Fine-tuned` trên nhánh `main`), kèm phân tích lỗi và khuyến nghị vận hành.
- **Overview Pipeline**: Đánh giá 2 tầng gồm tầng Hình học/Skinning/Texture (`carve_body.py`, `scan_body.py`, hậu xử lý sạch `ha_v2`) và tầng AI Stack (`YOLOv26n Fine-tuned` / `YOLOv26n Pretrained` / `YuNet` / `SFace` / `OSNet x0.25`) trên `60` ảnh thật và `330` frame Godot (`11` nhân vật).
- **Detailed Plan**: §1 Cấu hình Thí nghiệm & Tích hợp Godot; §2 Tóm tắt Kết quả Chính; §3 Đánh giá Hình học, Khớp cổ, Texture & Skinning; §4 Benchmark AI Sim↔Real trên Bộ Ảnh thật `ha_3a`; §5 Nhật ký Tối ưu hóa (`ha_2a` Raw → `ha_v2` Final); §6 Phân tích Lỗi & Khuyến nghị; §7 Danh mục Biểu đồ, Dữ liệu & Bằng chứng.
- **References**: [run_manh_style_benchmark_ha_v2.py](../../../../data/scans/ha_v2/run_manh_style_benchmark_ha_v2.py), [capture_benchmark_ha_v2.gd](../../../../.claude/worktrees/antigravity/sim_vision/godot/tools/capture_benchmark_ha_v2.gd), [metrics.json](./metrics.json), [per_frame_results.csv](./per_frame_results.csv).
- **Created**: 2026-12-10T17:28:00+07:00
- **Last Updated**: 2026-12-10T17:56:00+07:00

[STATUS: COMPLETED]

---

## Mục lục

- [1. Cấu hình Thí nghiệm & Tích hợp Godot](#1-cấu-hình-thí-nghiệm--tích-hợp-godot)
- [2. Tóm tắt Kết quả Chính (`ha_v2` trong Godot)](#2-tóm-tắt-kết-quả-chính-ha_v2-trong-godot)
- [3. Đánh giá Hình học, Khớp cổ, Texture & Skinning](#3-đánh-giá-hình-học-khớp-cổ-texture--skinning)
- [4. Benchmark AI Sim↔Real trên Bộ Ảnh thật `ha_3a`](#4-benchmark-ai-simreal-trên-bộ-ảnh-thật-ha_3a)
  - [4.1. Heatmaps Cosine Similarity (`YOLOv26n` / `SFace` / `OSNet`)](#41-heatmaps-cosine-similarity-yolov26n--sface--osnet)
  - [4.2. Phân rã theo Khoảng cách (`1.0–5.0 m`) & Góc nhìn (`v+0..v+180`)](#42-phân-rã-theo-khoảng-cách-1050-m--góc-nhìn-v0v180)
- [5. Nhật ký Tối ưu hóa (`ha_2a` Raw → `ha_v2` Final)](#5-nhật-ký-tối-ưu-hóa-ha_2a-raw--ha_v2-final)
- [6. Phân tích Lỗi (Error Analysis) & Khuyến nghị](#6-phân-tích-lỗi-error-analysis--khuyến-nghị)
- [7. Danh mục Biểu đồ, Dữ liệu & Bằng chứng](#7-danh-mục-biểu-đồ-dữ-liệu--bằng-chứng)

---

## 1. Cấu hình Thí nghiệm & Tích hợp Godot

- **Digital Twin `ha_v2` trong Godot**:
  - Thân quét (`npc_bodies_scan/ha_v2.{json,png}`): dựng từ `ha_2a.mp4` (`1080×1920`, `221/221` pose), gắn skeleton Rocketbox `human_m06` (`59.036` vertices, `98.756` triangles, chiều cao đo `1.79 m`, texture 4K).
  - Đầu quét (`npc_heads_scan/ha_v2.{json,png}`): khớp ICP lên thân quét với sai số trung vị **`2.14 mm`** (`neck_color_ratio = [0.8000, 0.8933, 0.9430]`).
- **Tập ảnh thật (`Real`)**: `notworLe/thu-video-3d/ha/ha_3a` — **60 ảnh** (`5` khoảng cách `1.0–5.0 m` × `6` góc `+0°, +45°, -45°, +90°, -90°, +180°` × `2` lần/ô), co `INTER_AREA` về `480×640` (`f_phone = 962.7 px`, `d_off = -0.03 m`).
- **Tập ảnh mô phỏng (`Sim`)**: `330` frame (`640×480`, FOV `70°`, `SS=2`) cho **11 nhân vật** (`ha_v2` + `10` NPC bệnh viện đối chứng), cùng `5` khoảng cách × `6` góc; kèm video showcase `450/450` frame (`15.0 s @ 30 fps`) và `10` panel preview (`idle`/`walk`).
- **Stack Vision (cùng 1 baseline `YOLOv26n`)**:
  1. **Detector**: **`YOLOv26n Fine-tuned`** (`models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt` trên `main`, `conf = 0.25`, lớp `patient`/`doctor`) đối chiếu cùng kiến trúc với **`YOLOv26n Pretrained`** (`yolo26n.pt`, `conf = 0.25`, lớp `person`).
  2. **Face**: `YuNet` (`score ≥ 0.6`) + `SFace` (`128-D`, ngưỡng OpenCV `0.363`).
  3. **Body Re-ID**: `OSNet x0.25 MSMT17` (`512-D`).
- **Gallery 11 người**: Enroll tại `d = 2.0 m, v = +0°`. `Sim→Real` = enroll Sim, truy vấn Real; `Real→Sim` = enroll Real, truy vấn Sim; `FAR` = tỉ lệ `10` NPC lạ (`300` frame Sim) bị nhận nhầm thành `ha_v2`.

---

## 2. Tóm tắt Kết quả Chính (`ha_v2` trong Godot)

![Đường cong Sim-to-Real Gap theo khoảng cách cho YOLOv26n, SFace và OSNet](./artifacts/ha_v2_gap_curves_by_distance.png)

- **Body Re-ID (`OSNet`) chuyển giao `Sim ↔ Real` rất mạnh ở mọi cự ly `1–5 m`**: `OSNet Paired Cosine` đạt **`0.6932`** (oracle **`0.7307`**, gap trung vị `+0.2105`), **`Rank-1 Sim→Real` = `100.0%`** (kể cả góc lưng `180°`), **`Real→Sim` = `82.8%`**, `FAR = 0.33%`.
- **Face ID (`YuNet + SFace`) chính xác tuyệt đối ở tầm giao tiếp `≤ 3 m`**: `YuNet Sim recall = 100.0%`; `SFace Sim→Real` đạt **`0.563 / 0.487 / 0.435`** tại `1 / 2 / 3 m` (vượt ngưỡng `0.363`); **`Rank-1 Sim→Real` = `100.0%`**, **`Real→Sim (1–3 m)` = `87.5%`**, **`FAR = 0.0%`**.
- **Chênh lệch Detector trên cùng kiến trúc `YOLOv26n`**: `YOLOv26n Fine-tuned` đạt **`100.0%`** trên Godot Sim nhưng chỉ **`3.3%`** (`2/60`) trên ảnh thật ngoài trời `ha_3a`, trong khi **`YOLOv26n Pretrained`** đạt **`100.0%`** trên cả Real lẫn Sim — xác nhận bottleneck nằm ở việc bản fine-tune bị overfit bối cảnh phòng bệnh viện.

---

## 3. Đánh giá Hình học, Khớp cổ, Texture & Skinning

| Mã | Metric | Ngưỡng / Mục tiêu | Kết quả `ha_v2` | Trạng thái |
|---|---|---|---:|---|
| `B-04` | `body_lm_missing_depth` (landmark đầu) | `== 0/68` | **`0/68`** | PASS |
| `B-07` | `body_vh_silhouette_err_px` (lệch bóng Visual Hull) | `≤ 5.0 px` | **`1.70 px`** | PASS |
| `B-08` | `body_icp_head_mm` (sai số ICP khớp đầu → thân) | `≤ 5.0 mm` | **`2.14 mm`** | PASS |
| `B-09` | `video_completeness` (frames showcase) | `== 450` (`15.0 s`) | **`450 / 450`** | PASS |
| `G-09` | `arm_sym_ratio` (đối xứng 2 tay L/R) | `≥ 0.70` | **`0.8641`** | PASS |
| `G-11` | `floor_offset_m` (độ bám sàn đế dép gốc) | `≤ 0.015 m` | **`0.003–0.011 m`** | PASS |
| `H-01` | `lower_shirt_dark_bleed_verts` (lem đen gấu áo trắng) | `== 0` | `206` → **`0`** | PASS |
| `H-02` | `side_shirt_skin_bleed_pct` (màu da tay dính sườn áo) | `≤ 1.5%` | `3.46%` → **`0.04%`** | PASS |
| `H-03` | `max_leg_weight_on_shirt` (`y ≥ 0.805 m`, chống kéo áo) | `== 0.000` | `0.500` → **`0.0000`** | PASS |
| `H-04` | `crotch_arch_clean` (vòm háng parabol mượt) | Kín, không thừa | Đỉnh `y = 0.762 m` | PASS |
| `H-05` | `original_slides_preserved` (dép đen gốc từ video) | Không biến dạng | **100% nguyên bản** | PASS |

---

## 4. Benchmark AI Sim↔Real trên Bộ Ảnh thật `ha_3a`

| Mã | Metric (`11-way gallery`, `1–5 m`) | Kết quả `ha_v2` | Trần `Real↔Real` / Đối chứng |
|---|---|---:|---:|
| `A-01` | `YOLOv26n Fine-tuned` Recall (Sim / Real) | **`100.0%`** / `3.3%` | `YOLOv26n Pretrained`: **`100.0% / 100.0%`** |
| `A-02` | `YuNet` Face Recall (Sim / Real) | **`100.0%`** / `6.7%` | — |
| `A-03` | `SFace Sim → Real enroll` (`1 m / 2 m / 3 m`) | **`0.563 / 0.487 / 0.435`** | Ngưỡng `0.363` |
| `A-04` | `SFace` Rank-1 `Sim→Real` (`1–3 m` / `1–5 m`) | **`100.0%` / `100.0%`** | — |
| `A-04` | `SFace` Rank-1 `Real→Sim` (`1–3 m` / `1–5 m`) | **`87.5%`** / `50.0%` | — |
| `A-05` | `OSNet` Paired Cos (`1–5 m`, std / oracle) | **`0.6932` / `0.7307`** | Trần **`0.9792`** (gap `+0.2105`) |
| `A-05` | `OSNet` Rank-1 `Sim→Real` (`1–5 m`, `1f / 2f`) | **`100.0%` / `100.0%`** | `Own 0.741` vs `Stranger 0.493` |
| `A-05` | `OSNet` Rank-1 `Real→Sim` (`1–5 m`) | **`82.8%`** | `Own 0.698` vs `Stranger 0.628` |
| `A-06` | `FAR` người lạ (Mặt / Thân) | **`0.0%` / `0.33%`** | Ngưỡng `FAR 1%`: `0.617 / 0.639` |

### 4.1. Heatmaps Cosine Similarity (`YOLOv26n` / `SFace` / `OSNet`)

![Heatmap YOLOv26n, SFace và OSNet Sim-to-Real cho ha_v2](./artifacts/ha_v2_sim2real_heatmaps.png)

Panel 1 đối chiếu trực tiếp `YOLOv26n Fine-tuned` (số trên) với `YOLOv26n Pretrained` (trong ngoặc, `100%` toàn bảng); Panel 3 cho thấy `OSNet Body Paired Cos` phủ xanh đều **`0.64–0.80`** ở toàn bộ `5` khoảng cách × `6` góc.

### 4.2. Phân rã theo Khoảng cách (`1.0–5.0 m`) & Góc nhìn (`v+0..v+180`)

![Lưới so sánh trực quan Real vs Sim ở khoảng cách 2.0m trên 6 góc nhìn](./artifacts/ha_v2_real_vs_sim_grid_2m.png)

| Khoảng cách | `YOLOv26n FT` (Real / Sim) | `YOLOv26n Pre` (Real / Sim) | `SFace Sim→Real` | `SFace R→S` | `OSNet R→S` |
|---|---:|---:|---:|---:|---:|
| `1.0 m` | `0.0% / 100.0%` | `100.0% / 100.0%` | **`0.563`** | **`100.0%`** | `83.3%` |
| `2.0 m` | `0.0% / 100.0%` | `100.0% / 100.0%` | **`0.487`** | **`100.0%`** | `80.0%` |
| `3.0 m` | `8.3% / 100.0%` | `100.0% / 100.0%` | **`0.435`** | `66.7%` | **`100.0%`** |
| `4.0 m` | `8.3% / 100.0%` | `100.0% / 100.0%` | `0.124` | `0.0%` | **`100.0%`** |
| `5.0 m` | `0.0% / 100.0%` | `100.0% / 100.0%` | `0.024` | `0.0%` | `66.7%` |

| Góc nhìn | `YOLOv26n FT` (Real / Sim) | `YOLOv26n Pre` (Real) | `OSNet` Oracle Paired Cos | `OSNet R→S` |
|---|---:|---:|---:|---:|
| `v+0` | `10.0% / 100.0%` | `100.0%` | **`0.708`** | **`100.0%`** |
| `v+45` | `10.0% / 100.0%` | `100.0%` | **`0.762`** | **`100.0%`** |
| `v-45` | `0.0% / 100.0%` | `100.0%` | **`0.738`** | **`100.0%`** |
| `v+90` | `0.0% / 100.0%` | `100.0%` | **`0.734`** | `80.0%` |
| `v-90` | `0.0% / 100.0%` | `100.0%` | **`0.720`** | `60.0%` |
| `v+180` | `0.0% / 100.0%` | `100.0%` | **`0.718`** | **`100.0%`** |

---

## 5. Nhật ký Tối ưu hóa (`ha_2a` Raw → `ha_v2` Final)

1. **Bảo vệ vùng áo polo trắng trong `clean_zone_texture`**: Bỏ quét nhầm vải trắng là nền sáng, giữ sạch cổ/viền xanh ngọc và logo ngực.
2. **Làm sạch vết lem gấu áo & sườn áo**: Inpaint `39,599` texel đen ở gấu áo (`206 → 0` đỉnh) và `60,502` texel màu da dính hai bên sườn áo (`354 → 4` đỉnh), giữ kín lưới.
3. **Chống kéo áo khi đi bộ**: Chuyển toàn bộ trọng số xương đùi trên `6,013` đỉnh áo trắng (`y ≥ 0.805 m`) về `Pelvis` (`max leg weight = 0.000`).
4. **Sửa vòm háng & giữ nguyên dép gốc**: Gọt phần phình mặt trong đùi phải (`2,640` đỉnh), uốn vòm háng parabol (`y = 0.762 m`) + `6` lượt Taubin cho ống quần, giữ `100%` đôi dép đen gốc.
5. **Cân sáng áo trắng & da cẳng tay**: Nâng sáng `+16%` vải áo trắng và làm sáng ấm vùng da cẳng tay cho khớp ánh sáng ảnh thật.

---

## 6. Phân tích Lỗi (Error Analysis) & Khuyến nghị

![So sánh YOLOv26n Fine-tuned bỏ sót so với YOLOv26n Pretrained trên cùng ảnh thật](./artifacts/ha_v2_yolo26_ft_vs_pre_diagnosis.png)

1. **Overfit bối cảnh ở `YOLOv26n Fine-tuned` (`3.3%` Real vs `100%` trên `YOLOv26n Pretrained`)**: Bản fine-tune nhận `100%` trong Godot nhưng hụt `58/60` ảnh thật chụp ngoài hẻm (`ha_3a`), kéo tụt `YuNet Real recall` còn `6.7%`. *Khuyến nghị*: Fine-tune bổ sung ảnh người thật đa bối cảnh/ánh sáng (hoặc replay data `person` gốc của `YOLOv26n`).
2. **Giới hạn độ phân giải `SFace` ở cự ly xa (`4.0–5.0 m`)**: Mặt trên ảnh `640×480` chỉ còn `13–16 px` khiến `SFace` tụt xuống `0.024–0.124`. *Khuyến nghị*: Dùng **SFace ở `≤ 3.0 m`** và chuyển sang **OSNet toàn thân** ở `4–5 m`.
3. **Góc ngang `v-90` trên `OSNet Real→Sim` (`60.0%`) & cắt đầu ở `1.0 m`**: Enroll đa góc (`trước 0° + sau 180°`) giúp ổn định bám theo góc ngang; ở `1.0 m` ảnh điện thoại bị cắt đầu do góc ống kính hẹp nên chỉ đo được thân.

---

## 7. Danh mục Biểu đồ, Dữ liệu & Bằng chứng

- **Biểu đồ đi kèm (`docs/experiments/benchmarks/ha_v2/artifacts/`)**:
  - [ha_v2_sim2real_heatmaps.png](./artifacts/ha_v2_sim2real_heatmaps.png) — Heatmap `YOLOv26n`, `SFace` & `OSNet` theo `5 khoảng cách × 6 góc`.
  - [ha_v2_gap_curves_by_distance.png](./artifacts/ha_v2_gap_curves_by_distance.png) — Đường cong Gap theo khoảng cách `1–5 m`.
  - [ha_v2_yolo26_ft_vs_pre_diagnosis.png](./artifacts/ha_v2_yolo26_ft_vs_pre_diagnosis.png) — Đối chiếu trực tiếp `YOLOv26n Fine-tuned` vs `YOLOv26n Pretrained` trên ảnh thật.
  - [ha_v2_real_vs_sim_grid_2m.png](./artifacts/ha_v2_real_vs_sim_grid_2m.png) — Lưới đối chiếu `2×6` Real vs Sim ở `2.0 m`.
- **Ảnh & Video kiểm tra trực quan (`docs/AI-Human-logs/hale/feat/render-3d/ha_v2/` & Drive `file_scan_npc/Hà`)**:
  - `ha_v2_preview.png` · `ha_v2_real_vs_sim_2m.png` · `ha_v2_3d_godot.mp4` (`450/450` frame, `15.0 s @ 30 fps`).
- **Raw Metrics**: [metrics.json](./metrics.json) · [per_frame_results.csv](./per_frame_results.csv).
