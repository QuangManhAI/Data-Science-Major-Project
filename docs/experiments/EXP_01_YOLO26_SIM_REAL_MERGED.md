# EXP-01 — Hợp Nhất Dữ Liệu & Huấn Luyện YOLO26n (Sim Godot + Real Hospital)

- **Motivation/Background**: Các model YOLO26n cũ train thuần trên dữ liệu mô phỏng Godot (`v6`, `v7-Boost`) đạt ~91% trên ảnh Sim nhưng sụp đổ hoàn toàn trên ảnh người thật ngoài đời (`4.39%`–`14.00%` mAP@50). Ngược lại, `yolo26n.pt` pretrained (COCO) nhận diện người nói chung tốt (`76.41%`) nhưng không phân biệt được `patient` vs `doctor` (`0.00% doctor`) và thiếu 15 lớp thiết bị y tế (`5.11%`).
- **Purpose**: Xây dựng pipeline ghép/tách dữ liệu chống rò rỉ (`v1` và `v2`) cùng cơ chế **4-Tier Domain-Masked `E2ELoss`** để nâng vượt trội khả năng nhận diện `patient` & `doctor` ngoài đời thực mà không làm quên 15 thiết bị bệnh viện.
- **Overview Pipeline**: (1) Gom cụm `Union-Find(base_stem, video/VLC prefix, sha256, dHash<=8)` tách dữ liệu Public sạch và cố định `Test_V1_Frozen` (926 ảnh); (2) Kiểm toán spot-check loại bỏ bộ nhãn nhiễm `giam_sat_benh_vien` ở Phase 2 và đưa `hospital_person` sạch vào `v2`; (3) So sánh `E1..E5` thuần túy trên tập `val` rồi chấm một lần duy nhất trên các tập Test đóng băng.
- **Detailed Plan**: §0 Toàn cảnh Quy mô Dữ liệu, Thời lượng Train & Việc đã làm; §1 Dữ liệu & Kiểm toán chống rò rỉ; §2 Cơ chế 4-Tier Domain-Masked `E2ELoss`; §3 Lựa chọn mô hình thuần Validation (`E1`–`E5`); §4 Kết quả đối chứng 5 cột mốc & hình ảnh Trước/Sau trên Test đóng băng; §5 Tái lập & Liên kết báo cáo chi tiết.
- **References**: [build_merged_hospital_dataset.py](../../scripts/data_pipeline/build_merged_hospital_dataset.py), [finetune_hospital_merged.py](../../scripts/train/finetune_hospital_merged.py), [eval_hospital_merged.py](../../scripts/eval/eval_hospital_merged.py), [hospital_merged_benchmark.md](../../experiments/results/hospital_merged_benchmark.md), [test_merged_pipeline.py](../../tests/test_merged_pipeline.py).
- **Created**: 2026-12-13T16:35:00+07:00
- **Last Updated**: 2026-12-13T17:55:00+07:00

[STATUS: COMPLETED]

---

## 0. Toàn Cảnh Quy Mô Dữ Liệu, Huấn Luyện & Việc Đã Làm

### 0.1. Quy mô nguồn dữ liệu đầu vào (`6,614` ảnh thô · `19,009` bounding boxes)

| Bộ dữ liệu nguồn | Số ảnh | Số boxes | Phân bố nhãn | Giai đoạn | Cách xử lý trong Pipeline |
|---|---:|---:|---|---|---|
| `ManhQuangAI/data-vision-robot-godot` *(Sim)* | **5,254** | **15,681** | Đủ **17 lớp** (`patient`, `doctor`, `15` thiết bị) | P1 & P2 | Giữ nguyên chuẩn `3,715 train / 655 val / 884 test` |
| `hospital2_filtered_doctor_nurse` *(Real)* | 503 | 1,545 | `354 patient`, `1,191 doctor` | P1 & P2 | Gom cụm `Union-Find` chia `70/15/15` chống leak |
| `patient_doctor_filtered_doctor` *(Real)* | 199 | 569 | `258 patient`, `311 doctor` | P1 & P2 | Gom cụm `_mp4`/`screenshot` + `dHash <= 8` chia `70/15/15` |
| `doctor_v2_filtered_doctor` *(Real)* | 313 | 313 | `313 doctor` (chỉ lớp `1`) | P1 & P2 | Lấy keyframe đa dạng (`d2` $\rightarrow$ `val`, `d1/d4/d5` $\rightarrow$ `train`, `0` $\rightarrow$ `test`) |
| `hospital_person_filtered_patient` *(Real)* | 226 | 542 | `542 patient` (chỉ lớp `0`) | **Phase 2** | Sạch $\rightarrow$ tách cụm phút `vlcsnap` vào `train / val / test_patient_cctv` |
| `giam_sat_benh_vien_filtered_patient` *(Real)* | 119 | 359 | `359` box (nhiễm nhãn) | **Phase 2** | **Loại khỏi `train`/`val`** (giữ file gốc, tách riêng `test_cctv_person_external`) |
| **Tổng nguồn Public Real** | **1,360** | **3,328** | `1,465 patient`, `1,815 doctor` *(+359 external)* | — | Tải về tại `data/hospital_doctor_nurse_yolo26/` |

### 0.2. Quy mô dữ liệu sau ghép & chống rò rỉ (`v1` vs `v2`)

| Phiên bản | Tập `train` (ảnh / boxes) | Tập `train` thực chạy (`pub2x`) | Tập `val` (ảnh / boxes) | `Test_V1_Frozen` | Lát cắt bổ sung | Audit SHA-256 & `dHash <= 8` |
|---|---|---|---|---|---|---|
| **Phase 1 (`v1`)** | **4,247** ảnh (`3,715 sim + 532 pub`)<br>**12,160** boxes (`Real: 427 pat / 1,091 doc`) | **4,779** lượt ảnh/ep (~299 batch) | **709** ảnh (`655 sim + 54 pub`)<br>**2,084** boxes | **926** ảnh (`884 sim + 42 pub`)<br>**3,209** boxes | — | **0** trùng / **0** leak |
| **Phase 2 (`v2`)** | **4,397** ảnh (`3,715 sim + 682 pub`)<br>**12,584** boxes (**Real: 851 pat / 1,091 doc**) | **5,079** lượt ảnh/ep (~318 batch) | **750** ảnh (`655 sim + 95 pub`)<br>**2,151** boxes (`Real: 102 pat / 92 doc`) | **926** ảnh (khớp SHA-256 `v1` 100%) | `27 test_patient_cctv` (41 boxes)<br>`119 test_cctv_person_external` | **0** trùng / **0** leak *(cả 10 cặp)* |

![Phân bố dữ liệu chi tiết theo nguồn, cân bằng Patient/Doctor và đủ 17 lớp](../../experiments/results/visualizations/merged_yolo26_data_split_distribution.png)

> [!NOTE]
> **Take-note chi tiết về phân bố Split Data (`v2` — tách bạch Bên Sim `1a` & Bên Real `1b`, đủ `Train / Val / Test`):**
> - **Panel `1a` — Bên Sim Godot (`5,254` ảnh, `15,681` boxes, đủ 17 lớp):**
>   - `Train`: `3,715` ảnh (`70.7%` Sim, chiếm `73.1%` mỗi epoch `pub2x`, `10,642` boxes) thuộc 11 cảnh gốc (`P: 1,358`, `EXP: 517`, `TGT: 345`, `TGT2: 207`, `U1..U8: 1,288`); `Val`: `655` ảnh (`12.5%`, `1,957` boxes) cùng 11 nhóm cảnh; `Test`: **`884` ảnh (`16.8%`, `3,082` boxes) tách hẳn sang 2 kịch bản robot mới (`INSPECT: 353`, `PATROL: 531`)**.
> - **Panel `1b` — Bên Tập Real (`846` ảnh sạch `v2` + `119` External = `965` từ `1,360` ảnh gốc) & Tổng Hợp Nhất `v2`:**
>   - `Train`: `682` ảnh sạch (nhân `pub2x` $\rightarrow$ **`1,364` lượt**, chiếm `26.9%` mỗi epoch `5,079` lượt; tổng hợp nhất `Train v2 = 3,715 + 682 = 4,397` ảnh); `Val`: `95` ảnh (chiếm `12.7%` trong **`750` `Val v2`**); `Test`: **`69` ảnh** gồm `42` `Test_V1_Frozen` (ghép cùng `884` Sim = **`926` `Test_V1_Frozen`**) + `27` `test_patient_cctv`; ngoài ra `119` ảnh `giam_sat` tách riêng sang `External`.
> - **Chi tiết từng nguồn Public sau khử trùng lặp & chia cụm (`1,015 + 226 + 119 = 1,360` ảnh gốc $\rightarrow$ `846` ảnh sạch dùng trong `train/val/Test_V1/CCTV` + `119` external):**
>   - `hospital2` (`407` sạch): `344 train` / `31 val` / `32 Test_V1_Frozen` (loại Roboflow `.rf.` trùng trong val/test).
>   - `patient_doctor` (`161` sạch): `143 train` / `8 val` / `10 Test_V1_Frozen`.
>   - `doctor_v2` (`60` keyframe đa dạng từ video `d1,d2,d4,d5`): `45 train` / `15 val` / **`0 Test_V1_Frozen`** (tránh làm thiên lệch test).
>   - `hospital_person` (`218` sạch ở `v2`, chỉ `0: patient`): `150 train` (`424` box) / `41 val` (`67` box) / `0 Test_V1` / **`27 test_patient_cctv` (`41` box)** — ghim sẵn cụm lớn `C00` (`96` ảnh) & `C07` (`11` ảnh) vào `train` để `dHash` không va chạm `v1`/`Sim`.
>   - `giam_sat_benh_vien` (`119` ảnh): **`0 train / 0 val / 0 Test_V1`** (giữ nguyên file gốc trên đĩa, chỉ tách riêng sang `test_cctv_person_external`).
> - **Tại sao `v2` thắng `Phase 1 (E3)`?** Ở `v1`, `train` Real lệch **`427 patient` vs `1,091 doctor` (`1 : 2.55`)**, `val` lệch **`35` vs `92`**. Sang `v2`, `train` tăng gấp đôi `patient` lên **`851` vs `1,091` (`1 : 1.28`)** và `val` đạt **`102` vs `92` (`~1 : 1`)**, giúp gỡ hoàn toàn thói quen gán nhầm bệnh nhân thành bác sĩ!
> - **4 lớp hiếm nhất trong 17 lớp (vùng hồng trên chart):** `water_dispenser` (`338` tổng / `212` train), `stretcher_cart` (`185` / `94` train), `wc_station` (`180` / `84` train), `elevator_doors` (`153` / `81` train) — giải thích vì sao `water_dispenser` và `stretcher_cart` nhạy hơn khi tắt `mosaic=0.0`.

### 0.3. Quy mô huấn luyện & toàn bộ công việc đã hoàn tất

- **Tổng thời lượng huấn luyện (`5` thí nghiệm độc lập trên Apple M4 MPS, `imgsz=640`, `batch=16`):** **`222.14 phút` (~3.7 giờ)** (`E1`: 43.46p, `E2`: 42.75p, `E3`: 47.18p, `E4`: 50.86p, `E5`: 37.89p) + đánh giá 5 cột mốc (`Pretrained`, `v6`, `v7-Boost`, `E3`, `E4`) + kiểm thử tự động `7/7 unit tests`.
- **Tóm tắt 6 hạng mục đã thực hiện trọn gói:**
  1. **Thu thập & Kiểm toán dữ liệu:** Tải `1,360` ảnh Public + `5,254` ảnh Godot Sim + `v7-Boost`/`yolo26n.pt`; xây pipeline `build_merged_hospital_dataset.py` tách cụm chống rò rỉ.
  2. **Kiểm toán chất lượng nhãn bằng mắt (Phase 2):** Soi lưới ảnh phát hiện 60–70% bác sĩ áo trắng trong `giam_sat_benh_vien` bị gán nhầm `patient` $\rightarrow$ loại khỏi `train`/`val`; giữ lại `hospital_person` sạch giúp cân bằng gấp đôi mẫu `patient` (`427` $\rightarrow$ `851` box).
  3. **Thiết kế Loss chuyên biệt cho hợp nhất nhãn khuyết:** Xây `4-Tier Domain-Masked E2ELoss` (mask theo tiền tố ảnh, gắn pickle-safe qua `on_train_start`).
  4. **Đo lường Baselines & Khắc phục bug evaluator:** Đánh giá công bằng `Pretrained`, `v6`, `v7-Boost`; phát hiện & sửa lỗi thứ tự `collapse_to_zero` trong `eval_hospital_merged.py` để đo đúng lát cắt `person_unified`.
  5. **Huấn luyện & Chọn lọc 0% rò rỉ Test:** Chạy A/B `E1..E5` chỉ chọn bằng `Composite Val Score` + `Guardrail` chống quên 17 lớp; chấm single-shot cuối trên tập Test đóng băng cho `E3` (Phase 1) và `E4` (Phase 2 Champion).
  6. **Đóng gói, Báo cáo & Chốt Git:** Viết report kèm đủ 9 biểu đồ/gallery trực quan, Model Card `models/yolo26n_hospital_merged_v2/`, YAML portable, chốt Decision Log `D-075..D-079` (`accepted`), kiểm tra `7/7 pytest` & push lên `origin/feat/yolo26-sim-real-merged`.

---

## 1. Dữ Liệu & Kiểm Toán Chống Rò Rỉ

- **Nguồn dữ liệu:** `ManhQuangAI/data-vision-robot-godot` (`5,254` ảnh Sim 17 lớp) + `Hale485/hospital-doctor-nurse-yolo26` (`hospital2`, `patient_doctor`, `doctor_v2`, bổ sung `hospital_person` ở `v2`).
- **Phát hiện kiểm toán Phase 2:** Qua soi mẫu bằng mắt, bộ `giam_sat_benh_vien_filtered_patient` (`119` ảnh) bị gắn nhầm 60–70% bác sĩ áo blouse trắng thành `0: patient` và rò rỉ 4/4 camera across splits $\rightarrow$ loại khỏi `train`/`val` và chỉ tách thành external person check (`test_cctv_person_external`). Trong khi đó, `hospital_person_filtered_patient` (`226` ảnh) có nhãn bệnh nhân/người thân sạch nên được tách theo cụm phút `vlcsnap` + `dHash <= 8` vào `v2`.
- **Quy mô tập `v2` (`data/hospital_merged_yolo26_v2/`):** `4,397 train` (`3,715 sim + 682 pub`: `851 patient`, `1,091 doctor`), `750 val`, `926 Test_V1_Frozen` (SHA-256 khớp `v1` 100%), `27 test_patient_cctv`. Audit tự động xác nhận **`0` trùng lặp SHA-256** và **`0` rò rỉ `dHash <= 8`** trên toàn bộ 10 cặp split.

![Spot-check 2 bộ Patient mới — Lý do loại giam_sat_benh_vien](../../experiments/results/visualizations/new_patient_datasets_label_spotcheck.jpg)

![Kiểm tra nhãn sạch hospital_person v2 (Val & Test CCTV)](../../experiments/results/visualizations/v2_hp_val_test_spotcheck.jpg)

---

## 2. Cơ Chế 4-Tier Domain-Masked `E2ELoss`

Gắn trực tiếp qua `on_train_start` (`pickle-safe`) vào cả hai nhánh `one2many` và `one2one` của `E2ELoss` (với `mosaic=0.0`, `pub2x` oversampling):

| Tiền tố ảnh | Nhóm nhãn thật sẵn có | Kênh bật gradient (`1.0`) | Kênh tắt gradient (`0.0`) |
|---|---|---|---|
| `sim_*` | Đủ 17 lớp bệnh viện | `[0..16]` | Không |
| `pub_h2_*`, `pub_pd_*` | 2 lớp người | `[0, 1]` | `[2..16]` |
| `pub_dv2_*` | Chỉ bác sĩ | `[1]` | `[0, 2..16]` |
| `pub_hp_*` | Chỉ bệnh nhân | `[0]` | `[1..16]` (bảo vệ cả `doctor` & thiết bị) |

---

## 3. Lựa Chọn Trên Validation (0% Rò Rỉ Test)

| Thí nghiệm | Init / Dataset | `val_real_2cls` (mAP50 / 50-95) | `val_real_patient` (mAP50 / 50-95) | `val_sim_17cls` (mAP50 / 50-95) | Composite Score | Kết luận |
|---|---|---:|---:|---:|---:|---|
| `E1_replay_unmasked_1x` | `v7-Boost` / `v1` | 61.44% / 30.02% | — | 95.73% / 72.42% | 51.220 | Baseline Replay |
| `E2_replay_masked_1x` | `v7-Boost` / `v1` | 56.59% / 30.50% | — | **96.15% / 72.54%** | 51.520 | Sạch lớp thiết bị |
| **`E3_pub2x_masked_lr8e4`** | `v7-Boost` / `v1` | **72.39% / 36.28%** | 24.63% / 11.52% (`val_v2`) | 95.82% / 72.61% | **54.445** (`48.235` trên `v2`) | **Phase 1 Winner** |
| **`E4_v2_pub2x_4tier_lr8e4`** | `v7-Boost` / `v2` | 69.74% / 35.40% | **92.19% / 53.15%** | 95.44% / 71.98% | **58.127** | **Phase 2 Champion** |
| `E5_v2_warm_from_phase1` | `E3` / `v2` | 67.50% / 32.77% | 90.40% / 51.36% | 95.54% / **73.09%** | 57.578 | Kém hơn joint `E4` |

![Quá trình huấn luyện & chọn Model trên Validation E1-E5](../../experiments/results/visualizations/merged_yolo26_val_ab_training.png)

![Chi tiết cải thiện Precision/Recall trên Real & Quá trình học Patient v2 trên Validation](../../experiments/results/visualizations/merged_yolo26_real_sim_pr_and_val4.png)

---

## 4. Đối Chứng 5 Cột Mốc Trên Test Đóng Băng (`imgsz=640`, MPS)

| Cột mốc | Real 2-Cls (`mAP50 / 50-95 / F1`) | Real `patient` / `doctor` (`mAP50`) | Real Person Unified (`mAP50`) | Patient CCTV (`mAP50 / F1`) | Sim 17-Cls (`custom mAP50 / 50-95`) | Latency (`P50 / FPS`) |
|---|---:|---:|---:|---:|---:|---:|
| `Pretrained COCO` | 5.63% / 2.86% / 12.28% | 11.26% / 0.00% | 76.41% | 91.12% / 91.36% *(1-cls)* | 5.11% / 2.26% | 7.14 ms / 125.1 |
| `Hospital v6` | 4.39% / 1.10% / 2.99% | 3.44% / 5.35% | 9.14% | 4.88% / 4.44% | **91.93% / 67.87%** | 6.54 ms / 131.8 |
| `Hospital v7-Boost` | 14.00% / 3.64% / 12.68% | 7.19% / 20.81% | 22.42% | 5.67% / 0.00% | 90.72% / 65.51% | 6.62 ms / 131.3 |
| `Phase 1 Winner (E3)` | 61.76% / 26.87% / 68.91% | 44.22% / 79.30% | 79.88% | 14.76% / 13.33% | 90.26% / 65.96% | 6.53 ms / 129.3 |
| **`Phase 2 Champion (E4)`** | **72.92% / 36.02% / 73.47%** | **60.76% / 85.08%** | **84.72%** | **90.43% / 90.00%** | 90.09% / **66.29%** | **6.64 ms / 128.7** |

![Biểu đồ so sánh 5 cột mốc trên tập Test đóng băng](../../experiments/results/visualizations/merged_yolo26_model_comparison.png)

![Tổng quan Real vs Sim Trade-off & Tỷ lệ Bắt đúng / Bỏ sót / Báo nhầm TP-FN-FP](../../experiments/results/visualizations/merged_yolo26_real_vs_sim_tradeoff.png)

![Bước nhảy nhận diện người thật: Patient vs Doctor vs Person Unified](../../experiments/results/visualizations/merged_yolo26_real_patient_doctor.png)

![Phân tích sâu 17 lớp trên Sim: Biến động Delta và Precision vs Recall](../../experiments/results/visualizations/merged_yolo26_sim_17cls_deepdive.png)

![Chi tiết 17 lớp trên Sim Test — Kiểm tra chống quên thiết bị](../../experiments/results/visualizations/merged_yolo26_per_class_17.png)

### 4.1. Các Điểm Đáng Chú Ý Sau Finetune (Cả Real Lẫn Sim)

- **Không đánh đổi mô phỏng để lấy ảnh thật:** Trên bản đồ `Real ↔ Sim`, `E4` tiến thẳng từ góc trên-trái (`14.0%, 90.7%`) sang vùng lý tưởng (`72.9%, 90.1%`), nâng số người thật bắt đúng từ **`9/127` $\rightarrow$ `90/127`**, `CCTV Patient` từ **`0/41` $\rightarrow$ `36/41`** (`FP` chỉ có `3`), trong khi trên Sim giữ **`2,674/3,082`** vật thể đúng và thậm chí **giảm số báo nhầm `FP` từ `176` $\rightarrow$ `169`**.
- **Trên Real (`Test_V1_Frozen` & `CCTV`):** Điểm mạnh nhất sau Phase 2 là **`Precision` tăng vọt** (`patient P`: `48.5%` $\rightarrow$ `70.9%`, `doctor P`: `68.7%` $\rightarrow$ `89.2%`, `CCTV P`: `27.0%` $\rightarrow$ `98.9%` trên PR curve / `92.3%` tại `0.25`), triệt tiêu lỗi gán nhầm bệnh nhân thành bác sĩ của Phase 1. Dư địa còn lại nằm ở **`patient Recall` trên tập ảnh thật tổng hợp (`46.9%`)**.
- **Trên Sim (`884` ảnh `custom evaluator`):** Nhiều lớp tăng mạnh độ sắc nét hộp & độ nhạy nhờ luyện chung với người thật: `elevator_doors` (**`+5.7% mAP50` / `+10.6% mAP50-95`**), `iv_stand` (**`+3.6%` / `+2.7%`**), `wc_station` (**`+5.0% mAP50-95`**, `Precision=100%`), `wheelchair` (`Precision +10.4%`). Ngược lại, **4 lớp Sim cần để ý bổ sung data hoặc hard-negative mining ở vòng sau** đều thuộc dạng *Precision rất cao (90–100%) nhưng Recall thấp*: `water_dispenser` (`R=57.1%`, `-8.6% mAP50`), `stretcher_cart` (`P=100%, R=62.9%`), `vital_monitor` (`R=69.4%`), `medical_trolley` (`R=76.4%`).

### 4.2. Hình Ảnh Thực Tế Trước & Sau Finetune (`v7-Boost` Trái vs `Phase 2 Champion` Phải)

- **Camera CCTV Bệnh nhân Việt Nam (`test_patient_cctv`):** `v7-Boost` bỏ sót toàn bộ người ở hành lang; `Phase 2 Champion` khoanh đúng từng người thành `patient` (`0.82`–`0.84`).

![Gallery CCTV Bệnh Nhân Việt Nam — test_patient_cctv](../../experiments/results/visualizations/merged_yolo26_test_gallery_patient_cctv.jpg)

- **Ảnh Thật Đa Lớp (`Test_V1_Frozen`):** `Phase 2 Champion` tách chuẩn `patient` (vàng) nằm giường/xe lăn và `doctor` (xanh) mặc áo blouse/scrubs.

![Gallery Ảnh Thật Đa Lớp — Test_V1_Frozen](../../experiments/results/visualizations/merged_yolo26_test_gallery_real.jpg)

- **Mô phỏng Godot 17 Lớp (`Test_V1_Frozen`):** Giữ vững toàn bộ 15 thiết bị y tế & nhân vật mô phỏng.

![Gallery Mô Phỏng Godot 17 Lớp — Test_V1_Frozen](../../experiments/results/visualizations/merged_yolo26_test_gallery_sim.jpg)

---

## 5. Tài Liệu & Kiểm Chứng Chi Tiết

- **Báo cáo HTML tương tác (mở trình duyệt, có phóng to ảnh & chuyển tab gallery):** [hospital_merged_report.html](../../experiments/results/hospital_merged_report.html)
- Báo cáo tóm tắt dễ đọc (kèm giải thích chỉ số cho người mới): [hospital_merged_benchmark.md](../../experiments/results/hospital_merged_benchmark.md)
- Nhật ký Prompt & Quyết định: [v0001_yolo26-sim-real-merged-pipeline.md](../AI-Human-logs/tuan/prompts/v0001_yolo26-sim-real-merged-pipeline.md), [Tuan.md](../AI-Human-logs/Tuan.md) (`D-075`–`D-079`).
- Kiểm thử tự động (`pytest tests/test_merged_pipeline.py -v`): **7/7 PASSED**.
