# Benchmark Sim-to-Real — Digital Twin `Nhat_sgod` (`human_m06`, Bản `v48` trong Godot)

- **Motivation/Background**: Xác thực chất lượng hình học 3D, skinning, texture và khả năng nhận diện Sim↔Real của model NPC digital twin `Nhat_sgod` (`human_m06`) trước khi chốt sử dụng trong môi trường bệnh viện Godot (`Patient_07`).
- **Purpose**: Tổng hợp đầy đủ kết quả benchmark giữa ảnh người thật (`Nhật_3a/auto_rename`) và mô phỏng Godot (`v1` Baseline vs `v48` Final Fixed đang import trong Godot), kèm chẩn đoán sai số và khuyến nghị vận hành.
- **Overview Pipeline**: Đánh giá tự động 2 tầng bằng `eval_nhat_full.py` (tầng Hình học/Rig/Skinning + tầng AI Stack `YOLO` / `YuNet` / `SFace` / `OSNet`) trên `60` ảnh thật và `300` frame Godot (`10` nhân vật), sau đó vẽ biểu đồ tổng hợp từ chuỗi log `v1..v48`.
- **Detailed Plan**: §1 Cấu hình Thí nghiệm & Tích hợp Godot; §2 Tổng hợp Kết quả Chính (`v1` vs `v48`); §3 Đánh giá Hình học, Khớp cổ & Skinning; §4 Benchmark AI Sim↔Real theo Khoảng cách & Góc nhìn; §5 Quỹ đạo Tối ưu hóa (`v1 → v48`) & Ghi chú các bản thử nghiệm sau (`v62`/`final`); §6 Phân tích Lỗi & Khuyến nghị; §7 Danh mục Biểu đồ & Bằng chứng.
- **References**: [eval_nhat_full.py](../../../../data/scans/nhat_eval/eval_nhat_full.py), [generate_comparison_report.py](../../../../data/scans/nhat_eval/generate_comparison_report.py), [npc_nhat_sgod.tscn](../../../../sim_vision/godot/scenes/props/npc_nhat_sgod.tscn), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-10T16:52:00+07:00
- **Last Updated**: 2026-12-10T16:52:00+07:00

[STATUS: COMPLETED]

---

## Mục lục

- [1. Cấu hình Thí nghiệm & Tích hợp Godot](#1-cấu-hình-thí-nghiệm--tích-hợp-godot)
- [2. Tóm tắt Kết quả Chính (`v1` Baseline vs `v48` trong Godot)](#2-tóm-tắt-kết-quả-chính-v1-baseline-vs-v48-trong-godot)
- [3. Đánh giá Hình học, Khớp cổ, Texture & Skinning](#3-đánh-giá-hình-học-khớp-cổ-texture--skinning)
- [4. Benchmark AI Sim↔Real trên Bộ Ảnh thật `Nhật_3a`](#4-benchmark-ai-simreal-trên-bộ-ảnh-thật-nhật_3a)
  - [4.1. Heatmaps Cosine Similarity (`v1` vs `v48`)](#41-heatmaps-cosine-similarity-v1-vs-v48)
  - [4.2. Phân rã theo Khoảng cách (`1.0–5.0 m`) & Góc nhìn (`v+0..v+180`)](#42-phân-rã-theo-khoảng-cách-1050-m--góc-nhìn-v0v180)
- [5. Quỹ đạo Tối ưu hóa (`v1 → v48`) & So sánh với Bản thử nghiệm `final`/`v62`](#5-quỹ-đạo-tối-ưu-hóa-v1--v48--so-sánh-với-bản-thử-nghiệm-finalv62)
- [6. Phân tích Lỗi (Error Analysis) & Khuyến nghị](#6-phân-tích-lỗi-error-analysis--khuyến-nghị)
- [7. Danh mục Biểu đồ, Dữ liệu & Bằng chứng](#7-danh-mục-biểu-đồ-dữ-liệu--bằng-chứng)

---

## 1. Cấu hình Thí nghiệm & Tích hợp Godot

- **Tích hợp trong Godot (phiên bản đang dùng: `v48`)**:
  - Scene NPC: [npc_nhat_sgod.tscn](../../../../sim_vision/godot/scenes/props/npc_nhat_sgod.tscn) (`PatientNhatSgod`, đặt tại `Patient_07` trong [room.tscn](../../../../sim_vision/godot/scenes/room.tscn#L1221-L1224)), dùng `tex_dir = "res://assets/models/human_m06/textures"`.
  - Cơ chế nạp twin trong [main.gd](../../../../sim_vision/godot/scripts/main.gd#L2290-L2319) và [npc_face.gd](../../../../sim_vision/godot/scripts/npc_face.gd): ánh xạ `human_m06` tới thân quét (`60.297` vertices, `96.391` triangles, `neck_color_ratio = [1.0095, 0.9924, 0.9912]`) và đầu quét (`8.947` vertices, `16.370` triangles) — khớp duy nhất với [v48_metrics.json](../../../../data/scans/nhat_eval/v48_metrics.json).
- **Tập ảnh thật (`Real`)**: `Nhật_Sgod/Nhật_3a/auto_rename/` — **60 ảnh** (`5` khoảng cách `1.0, 2.0, 3.0, 4.0, 5.0 m` × `6` góc `+0°, +45°, -45°, +90°, -90°, +180°` × `2` pose/ô), co bằng `INTER_AREA` về cạnh dài `640 px` (`480×640`).
- **Tập ảnh mô phỏng (`Sim`)**: `300` frame (`640×480`, FOV `70°`, `SS=2`) cho **10 nhân vật** (`human_m06` + `9` NPC bệnh viện: `patient_f02`, `patient_f08`, `patient_m02`, `patient_m05`, `patient_elder_f09`, `patient_elder_m03`, `patient_elder_m14`, `medical_doctor`, `medical_nurse`), cùng `5` khoảng cách × `6` góc; kèm `450/450` frame video showcase (`15.0s @ 30fps`) và `10` panel preview (`idle`/`walk`).
- **Stack Vision của robot**:
  1. **Detector**: `yolo26n_hospital_robot_best_map92.6.pt` (`conf = 0.25`, lớp `patient` / `doctor`).
  2. **Face**: `YuNet` (`score ≥ 0.6`, lọc trong nửa trên bbox YOLO) + `SFace` (`128-D`, ngưỡng OpenCV `0.363`).
  3. **Body Re-ID**: `OSNet x0.25 MSMT17` (`512-D`).
- **Cách chấm Gallery 10 người**: Ghi nhớ (enroll) tại `d = 2.0 m, v = +0°`. `Sim→Real` = enroll bằng ảnh Sim, truy vấn trên ảnh thật; `Real→Sim` = enroll bằng ảnh thật, truy vấn trên ảnh Sim; `FAR` = tỉ lệ `9` NPC lạ (`270` frame Sim) bị nhận nhầm thành `human_m06`.

---

## 2. Tóm tắt Kết quả Chính (`v1` Baseline vs `v48` trong Godot)

![Tổng hợp Hiệu năng AI và Chất lượng Hình học v1 vs v48](./artifacts/nhat_geometry_and_rank1_v1_vs_v48.png)

- **Nhận diện Mặt ở tầm giao tiếp (`1–3 m`) đạt rất cao**: `SFace Rank-1 Sim→Real (1–3 m)` tăng từ **`82.4%` (`v1`) → `94.1%` (`v48`, `+11.7%`)**; tính chung `1–5 m` tăng từ **`56.0%` → `72.0%` (`+16.0%`)** với **`FAR = 0.0%`**.
- **Nhận diện Toàn thân (`OSNet`) ổn định và tăng trên cả 2 chiều**: `Sim→Real (1–5 m)` đạt **`82.6%`** (`+2.2%`), `Real→Sim` tăng từ **`14.3%` → `22.2%` (`+7.9%`)**, paired cosine tăng **`0.5511 → 0.5851`** (`FAR = 0.0%`).
- **Tất cả lỗi hình học & texture đặc thù của `Nhat_sgod` đều vượt ngưỡng PASS ở `v48`**:
  - `hip_skin_bleed_pct`: `3.344% → 0.0%` (ngưỡng `≤ 1.5%`).
  - `crotch_walk_bulge_mm`: `27.05 mm → 10.46 mm` (ngưỡng `≤ 12.5 mm`).
  - `hair_glare_pct`: `3.741% → 0.049%` (ngưỡng `≤ 1.0%`).
  - `neck_gap_p95`: `14.15 mm → 7.156 mm` (`-6.99 mm`).
  - `forearm_dark_stain_pct`: `3.184% → 1.564%` (ngưỡng `≤ 2.0%`).
- **Điểm cần lưu ý**: `YOLO Sim recall` giảm nhẹ từ `96.7%` (`v1`) xuống `93.3%` (`v48`) do hụt ở `1.0 m` (`66.7%`) và `±90°` (`80.0%`); chiều `Real→Sim` của `OSNet` (`22.2%`) và `SFace (1–5 m)` (`42.9%`) vẫn thấp hơn chiều `Sim→Real` do khác biệt nền/ánh sáng giữa hành lang thật và Godot.

---

## 3. Đánh giá Hình học, Khớp cổ, Texture & Skinning

Bảng đối chiếu toàn bộ `20` chỉ số tầng hình học giữa [baseline_v1_metrics.json](../../../../data/scans/nhat_eval/baseline_v1_metrics.json) và [v48_metrics.json](../../../../data/scans/nhat_eval/v48_metrics.json):

| Mã | Metric | Ngưỡng / Mục tiêu | `v1` (Baseline) | `v48` (Godot hiện tại) | Chênh lệch (`Δ`) |
|---|---|---|---:|---:|---:|
| `B-09` | `video_completeness` (frames) | `== 450` (`15.0s`) | `601` | `450` | Đạt chuẩn `15.0s` |
| `G-01` | `neck_gap_med / p95 (mm)` | Theo sát viền cổ áo | `7.001 / 14.15` | `3.361 / 7.156` | `-6.99 mm` (`p95`) |
| `G-02` | `neck_hole_px_pct (±90°)` | Tham chiếu silhouette | `0.0161%` | `0.8698%` | `+0.8537%` |
| `G-03` | `neck_skin_deltaE` (raw → tint) | `≤ 5.0` | `6.67 → 4.92` | `3.79 → 3.48` | `-1.44` |
| `G-04` | `hair_glare_pct` | `≤ 1.0%` | `3.741%` | `0.049%` | `-3.692%` |
| `G-05` | `hair_luma_std` | `≤ 12.0` | `10.94` | `2.55` | `-8.39` |
| `G-06` | `eye_band_prot_max (mm)` | `≤ 4.0 mm` | `1.94` | `0.0` | `-1.94 mm` |
| `G-07` | `head_neck_tilt_deg` | `≤ 5.0°` | `1.72°` | `3.6°` | `+1.88°` |
| `G-08` | `connected_components` | `== 1` | `1` | `1` | `0` |
| `G-09` | `arm_sym_ratio` | `≥ 0.70` | `0.8846` | `0.9308` | `+0.0462` |
| `G-10` | `leg_sym_ratio` | `≥ 0.80` | `0.9263` | `0.8124` | `-0.1139` |
| `G-11` | `floor_offset_m` | `≤ 0.015 m` | `0.0053` | `0.0` | `-0.0053` |
| `G-12` | `silhouette_iou_mean` | Tham chiếu tổng thể | `0.7156` | `0.6596` | `-0.0560` |
| `G-13` | `walk_edge_stretch_p95` | `[0.80, 1.25]` | `1.1453` | `1.1627` | `+0.0174` |
| `G-14` | `walk_flipped_tris_pct` | Giảm tối đa | `0.4157%` | `0.3363%` | `-0.0794%` |
| `G-15` | `trunk_arm_pull_p98 (mm)` | Cô lập tay/thân | `51.06` | `47.24` | `-3.82 mm` |
| `N-01` | `hip_skin_bleed_pct` | `≤ 1.5%` | `3.344%` | `0.0%` | `-3.344%` |
| `N-02` | `forearm_dark_stain_pct` | `≤ 2.0%` | `3.184%` | `1.564%` | `-1.620%` |
| `N-03` | `crotch_walk_bulge_mm` | `≤ 12.5 mm` | `27.05 mm` | `10.46 mm` | `-16.59 mm` |
| `P-03` | `clothing_mean_deltaE` (Áo/Quần) | `≤ 8.0` | `3.36` (`3.46 / 3.26`) | `3.68` (`3.95 / 3.41`) | `+0.32` |

![Chẩn đoán khớp cổ v48 ở các góc yaw -90, +90, +180](./artifacts/nhat_v48_neck_seam_diag.png)

> Hình trên cho thấy đường ghép đầu (`head`, xanh lá) và cổ áo/thân (`body`, xanh dương) trên `v48` ở ba góc kiểm tra `yaw = -90°, +90°, +180°`, với phần hở mép cổ (`neck_hole_px_pct`) chỉ còn `0.87%` ở góc ngang và `0.27%` ở góc sau, khoảng hở khớp cổ `p95` giảm một nửa còn `7.156 mm`.

---

## 4. Benchmark AI Sim↔Real trên Bộ Ảnh thật `Nhật_3a`

| Metric | `v1` (Baseline) | `v48` (Godot hiện tại) | Trần `Real↔Real` | `Δ (v48 − v1)` |
|---|---:|---:|---:|---:|
| `A-01` YOLO Sim recall | `96.7%` | `93.3%` | Real: `76.7%` | `-3.4%` |
| `A-02` YuNet Sim recall (`0°, ±45°`) | `100.0%` | `100.0%` | Real: `83.3%` | `+0.0%` |
| `A-03` SFace paired cos (`1–5 m`) | `0.4002` | `0.4119` | `0.8471` | `+0.0117` |
| `A-04` SFace Rank-1 `Sim→Real` (`1–3 m`) | `82.4%` | **`94.1%`** | — | `+11.7%` |
| `A-04` SFace Rank-1 `Real→Sim` (`1–3 m`) | `87.5%` | `75.0%` | — | `-12.5%` |
| `A-04` SFace Rank-1 `Sim→Real` (`1–5 m`) | `56.0%` | **`72.0%`** | — | `+16.0%` |
| `A-04` SFace Rank-1 `Real→Sim` (`1–5 m`) | `57.1%` | `42.9%` | — | `-14.2%` |
| `A-05` OSNet paired cos (`1–5 m`) | `0.5511` | **`0.5851`** | `0.8945` | `+0.0340` |
| OSNet Rank-1 `Sim→Real` (`1–5 m`) | `80.4%` | **`82.6%`** | — | `+2.2%` |
| OSNet Rank-1 `Real→Sim` (`1–5 m`) | `14.3%` | **`22.2%`** | — | `+7.9%` |
| `A-06` FAR người lạ (Mặt / Thân) | `0.0% / 0.0%` | **`0.0% / 0.0%`** | — | `0.0%` |

### 4.1. Heatmaps Cosine Similarity (`v1` vs `v48`)

![Heatmap SFace và OSNet bản v48](./artifacts/nhat_v48_sim2real_heatmaps.png)

*So sánh trực tiếp với bản Baseline `v1` trước khi sửa:*

![Heatmap SFace và OSNet bản v1 Baseline](./artifacts/nhat_v1_sim2real_heatmaps.png)

Ở bản `v48`, vùng `1.0–2.0 m` của `SFace` (`0.49–0.62`) và `OSNet` (`0.51–0.77`, đặc biệt `2.0 m, 0°` tăng từ `0.70 → 0.77` và `2.0 m, +180°` tăng từ `0.64 → 0.70`) sáng rõ hơn so với `v1`; đồng thời `SFace` tại `5.0 m` cải thiện từ `0.09–0.16` lên `0.29–0.34`.

### 4.2. Phân rã theo Khoảng cách (`1.0–5.0 m`) & Góc nhìn (`v+0..v+180`)

![Đường cong hiệu năng Sim-to-Real theo khoảng cách và góc nhìn](./artifacts/nhat_sim2real_curves_v1_vs_v48.png)

| Khoảng cách | YOLO Real / Sim (`v48`) | SFace Paired Cos (`v1 → v48`) | OSNet Paired Cos (`v1 → v48`) |
|---|---:|---:|---:|
| `1.0 m` | `100.0% / 66.7%` | `0.495 → 0.511` | `0.522 → 0.559` |
| `2.0 m` | `100.0% / 100.0%` | `0.547 → 0.552` | `0.629 → 0.671` |
| `3.0 m` | `83.3% / 100.0%` | `0.420 → 0.374` | `0.520 → 0.548` |
| `4.0 m` | `50.0% / 100.0%` | `0.296 → 0.226` | `0.517 → 0.530` |
| `5.0 m` | `50.0% / 100.0%` | `0.123 → 0.315` | `0.521 → 0.533` |

| Góc nhìn | YOLO Real / Sim (`v48`) | OSNet Paired Cos (`v1 → v48`) |
|---|---:|---:|
| `v+0` | `100.0% / 100.0%` | `0.549 → 0.647` |
| `v+45` | `80.0% / 100.0%` | `0.585 → 0.615` |
| `v-45` | `90.0% / 100.0%` | `0.506 → 0.552` |
| `v+90` | `50.0% / 80.0%` | `0.590 → 0.561` |
| `v-90` | `80.0% / 80.0%` | `0.545 → 0.511` |
| `v+180` | `60.0% / 100.0%` | `0.522 → 0.545` |

---

## 5. Quỹ đạo Tối ưu hóa (`v1 → v48`) & So sánh với Bản thử nghiệm `final`/`v62`

![Quỹ đạo tối ưu hóa qua 44 lần lặp từ v1 đến v48](./artifacts/nhat_optimization_trajectory_v1_to_v48.png)

Trong `data/scans/nhat_eval/`, mô hình được tinh chỉnh qua `44` lần chạy (`v1` đến `v48`, trong đó [v18_metrics.json](../../../../data/scans/nhat_eval/v18_metrics.json) là mốc giảm `neck_gap_p95` xuống `7.19 mm` và `SFace Rank-1 S→R 1–3 m` đạt `100%`, còn [v48_metrics.json](../../../../data/scans/nhat_eval/v48_metrics.json) cân bằng lại toàn bộ mesh đầu/thân giảm còn `8.947 / 60.297` vertices và giữ `YOLO Sim recall = 93.3%`).

Ngoài bản `v48` đang gắn trong Godot, thư mục đánh giá còn lưu 2 bản thử nghiệm có mật độ lưới cao hơn là [v62_metrics.json](../../../../data/scans/nhat_eval/v62_metrics.json) và [final_metrics.json](../../../../data/scans/nhat_eval/final_metrics.json) (`head = 15.535 verts`, `body = 63.567 verts`):

| Chỉ số so sánh | `v48` (Đang dùng trong Godot) | `final` ([final_metrics.json](../../../../data/scans/nhat_eval/final_metrics.json)) | Nhận xét |
|---|---:|---:|---|
| `G-01 neck_gap_p95` | `7.156 mm` | **`2.689 mm`** | `final` khít cổ hơn |
| `G-14 walk_flipped_tris_pct` | `0.3363%` | **`0.0309%`** | `final` ít tam giác lật hơn khi đi bộ |
| `P-03 clothing_mean_deltaE` | `3.68` | **`3.07`** | `final` lệch màu quần áo ít hơn |
| `A-03 SFace paired cos` | `0.4119` | **`0.4292`** | `final` nhỉnh hơn nhẹ |
| `A-04 SFace Rank-1 S→R (1–3 m)` | `94.1%` | `94.1%` | Bằng nhau |
| `A-01 YOLO Sim recall` | **`93.3%`** (`1.0 m: 66.7%`, `v+180: 100%`) | `83.3%` (`1.0 m: 33.3%`, `v+180: 60%`) | **`v48` ổn định hơn hẳn cho pipeline detection** |
| `A-02 YuNet Sim recall` | **`100.0%`** | `93.3%` | **`v48` không sót mặt ở `0°, ±45°`** |

---

## 6. Phân tích Lỗi (Error Analysis) & Khuyến nghị

1. **Giới hạn độ phân giải ở cự ly xa (`4.0–5.0 m`)**:
   - `SFace paired cos` rơi xuống `0.226–0.315` (dưới ngưỡng `0.363`) khi đứng ở `4–5 m` vì mặt trên khung hình `640×480` quá nhỏ (`< 16 px`, tương đồng với kết quả ở [nhat_twins_eval.md](../../../../data/scans/nhat_twins_eval.md)).
   - *Khuyến nghị*: Dùng **SFace** trong tầm `1.0–3.0 m` (`Rank-1 Sim→Real = 94.1%`) và chuyển sang **OSNet toàn thân** ở tầm `> 3.0 m`.
2. **Bất đối xứng `Sim→Real` vs `Real→Sim` trên OSNet (`82.6%` vs `22.2%`)**:
   - Khi chỉ enroll bằng `1` ảnh thật tại `2.0 m, 0°`, embedding toàn thân chịu ảnh hưởng mạnh của ánh sáng/nền hành lang thật nên khi tìm lại trong Godot dễ tụt điểm so với các NPC cùng mặc đồ tối.
   - Theo [nhat_body_eval.md](../../../../data/scans/nhat_body_eval.md), riêng `human_m06` khi enroll **2 góc (nhìn thẳng + quay lưng)** tăng tỉ lệ bám đúng trong Godot từ `58%` lên **`86%`**.
   - *Khuyến nghị*: Luôn dùng enroll đa góc (`trước + sau`) khi vận hành theo dõi bệnh nhân.
3. **YOLO recall ở cự ly gần `1.0 m` (Sim `66.7%`) và tầm xa `4–5 m` (Real `50.0%`) / góc ngang `v+90` (Real `50.0%`)**:
   - Áo quần đen toàn thân của `Nhat_sgod` làm giảm độ tương phản với bóng tối/nền ở `v+90`/`v+180` ngoài đời, còn ở `1.0 m` trong Sim người chiếm phần lớn khung hình khiến detector `yolo26n_hospital_robot_best_map92.6.pt` dễ hụt box.
   - *Khuyến nghị*: Nếu triển khai model fine-tune YOLO mới, cần bổ sung dữ liệu người mặc đồ tối ở góc ngang/sau và ảnh cận `1.0 m`.

---

## 7. Danh mục Biểu đồ, Dữ liệu & Bằng chứng

- **Biểu đồ đi kèm trong báo cáo (tại `docs/experiments/benchmarks/nhat_sgod/artifacts/`)**:
  - [nhat_geometry_and_rank1_v1_vs_v48.png](./artifacts/nhat_geometry_and_rank1_v1_vs_v48.png) — Tổng hợp Rank-1/Recall AI và % so ngưỡng các chỉ số hình học/lỗi (`v1` vs `v48`).
  - [nhat_v48_sim2real_heatmaps.png](./artifacts/nhat_v48_sim2real_heatmaps.png) — Heatmap `SFace` & `OSNet` Paired Cosine theo `Khoảng cách × Góc` (`v48`).
  - [nhat_v1_sim2real_heatmaps.png](./artifacts/nhat_v1_sim2real_heatmaps.png) — Heatmap đối chứng bản `v1` Baseline.
  - [nhat_sim2real_curves_v1_vs_v48.png](./artifacts/nhat_sim2real_curves_v1_vs_v48.png) — Đường cong theo khoảng cách (`1–5 m`) và 6 góc nhìn (`v+0..v+180`).
  - [nhat_optimization_trajectory_v1_to_v48.png](./artifacts/nhat_optimization_trajectory_v1_to_v48.png) — Quỹ đạo tối ưu hóa qua `44` lần chạy (`v1 → v48`).
  - [nhat_v48_neck_seam_diag.png](./artifacts/nhat_v48_neck_seam_diag.png) — Ảnh kiểm tra silhouette đường nối đầu–cổ bản `v48`.
- **Ảnh & Video kiểm tra trực quan nội bộ (`.gitignore`, chỉ xem cục bộ)**:
  - Grid Real vs Sim `2.0 m × 6 góc`: [nhat_real_vs_sim_grid.png](../../../../face_versions_preview/nhat_real_vs_sim_grid.png)
  - Preview 10 panel (`idle`/`walk` + cận mặt): [nhat_preview.png](../../../../face_versions_preview/nhat_preview.png)
  - Walk check 8 pha bước đi: [nhat_walk_check.png](../../../../face_versions_preview/nhat_walk_check.png)
  - Video showcase `450/450` frame (`15.0s @ 30fps`): [nhat_3d_godot.mp4](../../../../face_versions_preview/nhat_3d_godot.mp4)
- **Raw Metrics & Báo cáo liên quan**:
  - [baseline_v1_metrics.json](../../../../data/scans/nhat_eval/baseline_v1_metrics.json) · [v18_metrics.json](../../../../data/scans/nhat_eval/v18_metrics.json) · [v48_metrics.json](../../../../data/scans/nhat_eval/v48_metrics.json) · [final_metrics.json](../../../../data/scans/nhat_eval/final_metrics.json)
  - [nhat_sim2real_benchmark.md](../../../../face_versions_preview/nhat_sim2real_benchmark.md) · [nhat_twins_eval.md](../../../../data/scans/nhat_twins_eval.md) · [nhat_body_eval.md](../../../../data/scans/nhat_body_eval.md)
