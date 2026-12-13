# EXP-01 — Hợp Nhất Dữ Liệu & Huấn Luyện YOLO26n (Sim Godot + Real Hospital)

- **Motivation/Background**: Các model YOLO26n cũ train thuần trên dữ liệu mô phỏng Godot (`v6`, `v7-Boost`) đạt ~91% trên ảnh Sim nhưng sụp đổ hoàn toàn trên ảnh người thật ngoài đời (`4.39%`–`14.00%` mAP@50). Ngược lại, `yolo26n.pt` pretrained (COCO) nhận diện người nói chung tốt (`76.41%`) nhưng không phân biệt được `patient` vs `doctor` (`0.00% doctor`) và thiếu 15 lớp thiết bị y tế (`5.11%`).
- **Purpose**: Xây dựng pipeline ghép/tách dữ liệu chống rò rỉ (`v1` và `v2`) cùng cơ chế **4-Tier Domain-Masked `E2ELoss`** để nâng vượt trội khả năng nhận diện `patient` & `doctor` ngoài đời thực mà không làm quên 15 thiết bị bệnh viện.
- **Overview Pipeline**: (1) Gom cụm `Union-Find(base_stem, video/VLC prefix, sha256, dHash<=8)` tách dữ liệu Public sạch và cố định `Test_V1_Frozen` (926 ảnh); (2) Kiểm toán spot-check loại bỏ bộ nhãn nhiễm `giam_sat_benh_vien` ở Phase 2 và đưa `hospital_person` sạch vào `v2`; (3) So sánh `E1..E5` thuần túy trên tập `val` rồi chấm một lần duy nhất trên các tập Test đóng băng.
- **Detailed Plan**: §1 Dữ liệu & Kiểm toán chống rò rỉ; §2 Cơ chế 4-Tier Domain-Masked `E2ELoss`; §3 Lựa chọn mô hình thuần Validation (`E1`–`E5`); §4 Kết quả đối chứng 5 cột mốc & hình ảnh Trước/Sau trên Test đóng băng; §5 Tái lập & Liên kết báo cáo chi tiết.
- **References**: [build_merged_hospital_dataset.py](../../scripts/data_pipeline/build_merged_hospital_dataset.py), [finetune_hospital_merged.py](../../scripts/train/finetune_hospital_merged.py), [eval_hospital_merged.py](../../scripts/eval/eval_hospital_merged.py), [hospital_merged_benchmark.md](../../experiments/results/hospital_merged_benchmark.md), [test_merged_pipeline.py](../../tests/test_merged_pipeline.py).
- **Created**: 2026-12-13T16:35:00+07:00
- **Last Updated**: 2026-12-13T16:38:00+07:00

[STATUS: COMPLETED]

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

![Bước nhảy nhận diện người thật: Patient vs Doctor vs Person Unified](../../experiments/results/visualizations/merged_yolo26_real_patient_doctor.png)

![Chi tiết 17 lớp trên Sim Test — Kiểm tra chống quên thiết bị](../../experiments/results/visualizations/merged_yolo26_per_class_17.png)

### 4.1. Hình Ảnh Thực Tế Trước & Sau Finetune (`v7-Boost` Trái vs `Phase 2 Champion` Phải)

- **Camera CCTV Bệnh nhân Việt Nam (`test_patient_cctv`):** `v7-Boost` bỏ sót toàn bộ người ở hành lang; `Phase 2 Champion` khoanh đúng từng người thành `patient` (`0.82`–`0.84`).

![Gallery CCTV Bệnh Nhân Việt Nam — test_patient_cctv](../../experiments/results/visualizations/merged_yolo26_test_gallery_patient_cctv.jpg)

- **Ảnh Thật Đa Lớp (`Test_V1_Frozen`):** `Phase 2 Champion` tách chuẩn `patient` (vàng) nằm giường/xe lăn và `doctor` (xanh) mặc áo blouse/scrubs.

![Gallery Ảnh Thật Đa Lớp — Test_V1_Frozen](../../experiments/results/visualizations/merged_yolo26_test_gallery_real.jpg)

- **Mô phỏng Godot 17 Lớp (`Test_V1_Frozen`):** Giữ vững toàn bộ 15 thiết bị y tế & nhân vật mô phỏng.

![Gallery Mô Phỏng Godot 17 Lớp — Test_V1_Frozen](../../experiments/results/visualizations/merged_yolo26_test_gallery_sim.jpg)

---

## 5. Tài Liệu & Kiểm Chứng Chi Tiết

- Báo cáo tóm tắt dễ đọc (kèm giải thích chỉ số cho người mới): [hospital_merged_benchmark.md](../../experiments/results/hospital_merged_benchmark.md)
- Nhật ký Prompt & Quyết định: [v0001_yolo26-sim-real-merged-pipeline.md](../AI-Human-logs/tuan/prompts/v0001_yolo26-sim-real-merged-pipeline.md), [Tuan.md](../AI-Human-logs/Tuan.md) (`D-075`–`D-079`).
- Kiểm thử tự động (`pytest tests/test_merged_pipeline.py -v`): **7/7 PASSED**.
