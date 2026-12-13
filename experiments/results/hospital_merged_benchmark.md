# Báo Cáo Kết Quả: Hợp Nhất & Huấn Luyện YOLO26n Cho Robot Bệnh Viện (Sim + Real)

> **Đọc nhanh 10 giây — Kết luận chính:**
> - **Vấn đề ban đầu:** Các model cũ train thuần trên mô phỏng Godot (`v6`, `v7-Boost`) chỉ nhận diện giỏi đồ vật mô phỏng (**~91%**), nhưng **gần như mù hoàn toàn với người thật ngoài đời** (**4.4% – 14.0%**). Ngược lại, `YOLO26n Pretrained (COCO)` thấy người tốt (**76.4%**) nhưng **không phân biệt được Bác sĩ vs Bệnh nhân** (**0.0% doctor**) và không biết thiết bị y tế (**5.1%**).
> - **Giải pháp & Kết quả Phase 2 Champion (`E4_v2_pub2x_4tier_lr8e4`):**
>   1. **Nhận diện ảnh thật (`patient` + `doctor`):** tăng vọt từ **`14.00%` → `72.92%` mAP@50** (+**58.92 điểm**), `doctor` đạt **`85.08%`**, `patient` đạt **`60.76%`**. Riêng khả năng phát hiện **con người nói chung (`person_unified`) đạt `84.72%`** — vượt xa bản gốc COCO (`76.41%`).
>   2. **Camera CCTV bệnh nhân Việt Nam (`test_patient_cctv`):** tăng từ **`5.67%` (`v7-Boost`) → `14.76%` (`Phase 1`) → `90.43%` mAP@50** (**`F1 = 90.00%`**).
>   3. **Chống quên 15 loại thiết bị bệnh viện (Sim 17 lớp):** giữ nguyên **`90.09%` mAP@50** (`mAP@50-95 = 66.29%` — thậm chí cao hơn cả `v7-Boost` gốc `65.51%`).
>   4. **Tốc độ thực tế:** **`6.64 ms/ảnh` (`128.7 FPS`)** trên Apple M4 MPS (`imgsz=640`) — dư chuẩn realtime cho robot.

---

## 1. Giải Thích Nhanh Các Chỉ Số (Cho Người Đọc Nhanh)

| Chỉ số | Nghĩa đơn giản | Càng cao / Càng thấp là tốt? |
|---|---|---|
| **mAP@50 (%)** | Độ chính xác phát hiện & phân loại đúng nhãn khi khung đoán khớp $\ge 50\%$ với nhãn thật | **Càng cao càng tốt** (tối đa 100%) |
| **mAP@50-95 (%)** | Độ khắt khe của khung viền (đo trung bình từ khớp 50% đến 95% — khung ôm sát vật mới cao) | **Càng cao càng tốt** |
| **F1 @ conf=0.25 (%)** | Điểm cân bằng giữa *không bỏ sót (Recall)* và *không báo nhầm (Precision)* ở ngưỡng chạy thực tế `0.25` | **Càng cao càng tốt** |
| **Test_V1_Frozen** | Bộ Test chuẩn **926 ảnh** đóng băng từ Phase 1 (`884` Sim + `42` Real đa lớp) — **cấm đụng khi tune** | Bảo chứng **0% rò rỉ dữ liệu** |

---

## 1.5. Toàn Cảnh Quy Mô Dữ Liệu, Lần Train & Việc Đã Làm

### Bảng quy mô nguồn dữ liệu (`6,614` ảnh gốc · `19,009` boxes $\rightarrow$ `v1` & `v2`)

| Nguồn / Phiên bản | Quy mô ảnh & Boxes | Phân bố người thật (`patient` / `doctor`) | Trạng thái sử dụng |
|---|---:|---:|---|
| **Sim Godot** (`ManhQuangAI`) | `5,254` ảnh · `15,681` boxes *(17 lớp)* | Sim `2,402` người + `13,279` thiết bị | Giữ `3,715 train / 655 val / 884 test` |
| **Public Real gốc (5 bộ HF)** | `1,360` ảnh · `3,328` boxes *(5 thư mục)* | `hospital2` (503) · `patient_doctor` (199) · `doctor_v2` (313) · `hospital_person` (226) · `giam_sat` (119) | Dùng **4 bộ sạch** (`1,241` ảnh); **loại `giam_sat` (`119` ảnh)** khỏi train/val vì nhầm nhãn bác sĩ |
| **Merged `v1` (Phase 1)** | `4,247` train (`4,779` khi `pub2x`) · `709` val · `926` Test | `427 patient` / `1,091 doctor` | `0` SHA-256 / `0` dHash leak |
| **Merged `v2` (Phase 2)** | **`4,397` train (`5,079` khi `pub2x`)** · `750` val · `926` `Test_V1` · `27` CCTV · `119` Ext | **`851 patient` / `1,091 doctor`** *(cân bằng)* | **`Test_V1` giữ nguyên 100%** · `0` leak cả 10 cặp |

![Phân bố dữ liệu chi tiết theo nguồn, cân bằng Patient/Doctor và 17 lớp](visualizations/merged_yolo26_data_split_distribution.png)

> **Take-note nhanh về phân bố Split Data (`v2` — tách bạch Bên Sim `1a` & Bên Real `1b`, đủ `Train / Val / Test`):**
> - **Panel `1a` — Bên Sim Godot (`5,254` ảnh · `15,681` boxes, 17 lớp):** `3,715` Train (`70.7%` Sim / `73.1%` epoch, cảnh `P/EXP/TGT/U1..U8`) · `655` Val (`12.5%`) · **`884` Test (`16.8%`, 2 kịch bản riêng `INSPECT: 353`, `PATROL: 531`)**.
> - **Panel `1b` — Bên Tập Real (`846` sạch + `119` Ext) & Tổng `v2`:** Real có `682` Train (`pub2x = 1,364` lượt = `26.9%` epoch), `95` Val (`12.7%` Val `v2`), `69` Test (`42 Test_V1 + 27 CCTV`) và `119` Ext. Gộp chung `v2`: **`4,397` Train (`5,079 pub2x`) · `750` Val (`655+95`) · `926` `Test_V1` (`884+42`) + `27` CCTV**.
> - **Chia từng bộ Public thật sạch:** `hospital2` (`344 train / 31 val / 32 Test_V1`), `patient_doctor` (`143 / 8 / 10`), `doctor_v2` (`45 / 15 / 0 Test_V1` để khỏi lệch test), `hospital_person` (`150 / 41 / 0 Test_V1 / 27 CCTV Patient`), và `giam_sat_benh_vien` (`0 train / 0 val / 119 External Only`).
> - **Bước ngoặt cân bằng `v1 → v2`:** `v1` bị lệch `Patient : Doctor = 427 : 1,091` (`1 : 2.55`); `v2` kéo lên **`851 : 1,091` (`1 : 1.28`)** và `Val` cân **`102 : 92`** $\rightarrow$ chấm dứt lỗi nhận nhầm bệnh nhân thành bác sĩ.
> - **4 lớp Sim hiếm nhất (`< 220` box train):** `water_dispenser` (`212`), `stretcher_cart` (`94`), `wc_station` (`84`), `elevator_doors` (`81`) — giải thích trực tiếp độ nhạy thấp hơn ở `water_dispenser` & `stretcher_cart`.

### Quy mô huấn luyện & tóm tắt toàn bộ các bước đã làm
- **Tổng 5 lượt train (`222.14 phút` ~ 3.7 giờ trên Apple M4 MPS, `imgsz=640, batch=16`):** `E1` (43.46p) $\rightarrow$ `E2` (42.75p) $\rightarrow$ `E3` (47.18p, thắng Phase 1) $\rightarrow$ `E4` (**50.86p, Phase 2 Champion**) $\rightarrow$ `E5` (37.89p, warm-start từ E3).
- **Những gì đã hoàn thiện:**
  1. Tải & kiểm toán toàn bộ dữ liệu + weights (`yolo26n.pt`, `v6`, `v7-Boost`).
  2. Xây pipeline `Union-Find` chống leak + giữ bất biến `Test_V1_Frozen`; soi mắt phát hiện & loại bộ nhiễm nhãn `giam_sat_benh_vien`, bổ sung `hospital_person` sạch ở `v2`.
  3. Viết cơ chế `4-Tier Domain-Masked E2ELoss` (bảo vệ 15 lớp thiết bị và lớp đối nghịch) + sửa bug thứ tự `collapse_to_zero` trong evaluator.
  4. Chạy A/B `E1..E5` chỉ chọn qua `val`, chấm single-shot trên Test đóng băng, sinh đủ 9 biểu đồ/gallery trực quan, Model Card, YAML di động, chốt Decision Log (`D-075`–`D-079`) & kiểm chứng `7/7 unit tests PASSED`.

---

## 2. Bảng Điểm Tổng Kết 5 Cột Mốc (Cùng `imgsz=640`, Tập Test Đóng Băng)

| Cột mốc Model | Real 2-Lớp (`patient`/`doctor`)<br>mAP@50 / 50-95 / F1 | Real Người (`person_unified`)<br>mAP@50 / F1 | CCTV Bệnh Nhân Mới (`test_patient_cctv`)<br>mAP@50 / 50-95 / F1 | Sim 2-Lớp Người<br>mAP@50 | Sim Đủ 17 Lớp (Chống Quên)<br>mAP@50 / 50-95 | Tốc độ<br>P50 / FPS |
|---|---:|---:|---:|---:|---:|---:|
| **1. Pretrained COCO (`yolo26n.pt`)** | 5.63% / 2.86% / 12.28% *(0% doctor)* | 76.41% / 71.93% | 91.12% / 69.53% / 91.36% *(coi mọi người là person)* | 29.12% | 5.11% / 2.26% | 7.14 ms / 125.1 |
| **2. Hospital v6 (cũ, thuần Sim)** | 4.39% / 1.10% / 2.99% | 9.14% / 5.97% | 4.88% / 1.13% / 4.44% | 94.12% | **91.93% / 67.87%** | 6.54 ms / 131.8 |
| **3. Hospital v7-Boost (cũ, thuần Sim)** | 14.00% / 3.64% / 12.68% | 22.42% / 15.49% | 5.67% / 1.28% / 0.00% | **94.38%** | 90.72% / 65.51% | 6.62 ms / 131.3 |
| **4. Phase 1 Winner (`E3`, 3 Public + Sim)** | 61.76% / 26.87% / 68.91% | 79.88% / 73.95% | 14.76% / 5.14% / 13.33% *(bắt đúng người 79.9% nhưng hay gán nhầm doctor)* | 94.01% | 90.26% / 65.96% | 6.53 ms / 129.3 |
| **5. Phase 2 Champion (`E4`, 4 Public + Sim)** | **72.92% / 36.02% / 73.47%** | **84.72% / 78.37%** | **90.43% / 58.03% / 90.00%** | 93.36% | 90.09% / **66.29%** | **6.64 ms / 128.7** |

### Chi tiết bứt phá từng lớp người trên ảnh thật (`Test_V1_Frozen`)

| Lớp đối tượng thật | `Pretrained COCO` | `Hospital v6` | `Hospital v7-Boost` | `Phase 1 (E3)` | **`Phase 2 Champion (E4)`** |
|---|---:|---:|---:|---:|---:|
| **`patient` (mAP@50 / 50-95)** | 11.26% / 5.72% | 3.44% / 0.62% | 7.19% / 2.30% | 44.22% / 14.70% | **60.76% / 26.76%** (+16.54 so với P1) |
| **`doctor` (mAP@50 / 50-95)** | 0.00% / 0.00% | 5.35% / 1.59% | 20.81% / 4.98% | 79.30% / 39.04% | **85.08% / 45.29%** (+5.78 so với P1) |

![Biểu đồ tổng quan 5 cột mốc](visualizations/merged_yolo26_model_comparison.png)

![Tổng quan Real vs Sim Trade-off & Bắt đúng / Bỏ sót / Báo nhầm TP-FN-FP](visualizations/merged_yolo26_real_vs_sim_tradeoff.png)

![Tiến bộ Patient vs Doctor vs Person Unified](visualizations/merged_yolo26_real_patient_doctor.png)

![Phân tích Precision-Recall trên Real & Quá trình học Patient Phase 2](visualizations/merged_yolo26_real_sim_pr_and_val4.png)

### 2.5. Một Vài Điểm Đáng Chú Ý Nhất Sau Finetune (Trên Cả Real & Sim)

1. **Không phải đánh đổi Sim để lấy Real:** Trên Sim (`3,082` boxes), `E4` vẫn bắt đúng `2,674` vật thể (nhỉnh hơn ở độ ôm sát box `mAP50-95: 65.5% → 66.3%`) và thậm chí **giảm báo nhầm (`FP: 176 → 169`)**, đồng thời đẩy số người bắt đúng ngoài đời từ **`9/127` → `90/127`** và `CCTV` từ **`0/41` → `36/41`**.
2. **Trên Real — Báo nhầm giảm mạnh, chỉ còn thiếu một ít độ nhạy (`Recall`) ở `patient` khó:** `Precision` nhảy từ `48.5% → 70.9%` (`patient`), `68.7% → 89.2%` (`doctor`) và `98.9%` (`CCTV`), chứng tỏ model phân biệt `patient` vs `doctor` rất chắc tay; dư địa cải thiện tiếp là nâng `Recall` của `patient` trên ảnh góc hẹp/nằm giường (`46.9%`).
3. **Trên Sim 17 lớp — Khung viền nét hơn ở nhiều lớp, chỉ hụt Recall nhẹ ở 3–4 thiết bị đặc thù:** `elevator_doors` tăng **`+5.7%` mAP@50 / `+10.6%` mAP@50-95**, `iv_stand` tăng **`+3.6%` / `+2.7%`**, `wc_station` tăng **`+5.0%` mAP@50-95**; ngược lại `water_dispenser` (`-8.6% mAP50`, `R=57.1%`) và `stretcher_cart` (`P=100%` nhưng `R=62.9%`) là những lớp Sim đáng bổ sung góc chụp nhất ở vòng tiếp theo.

![Phân tích sâu 17 lớp Sim: Biến động Delta và Precision vs Recall](visualizations/merged_yolo26_sim_17cls_deepdive.png)

---

## 3. Hình Ảnh Thực Tế: Trước & Sau Finetune (Test Đóng Băng)

### 3a. Camera CCTV Bệnh Nhân Việt Nam (`test_patient_cctv`)
Model cũ `v7-Boost` (trái) **bỏ sót 100%** bệnh nhân ngoài hành lang; **`Phase 2 Champion` (phải)** khoanh chính xác từng người thành `patient` với độ tự tin `0.82 – 0.84`.
![Gallery CCTV Patient](visualizations/merged_yolo26_test_gallery_patient_cctv.jpg)

### 3b. Ảnh Bệnh Viện Thực Tế Đa Lớp (`Test_V1_Frozen` — Bệnh nhân & Bác sĩ)
Để ý dòng 3 & 4: `v7-Boost` (trái) từng nhận nhầm y tá thành `patient 0.44` và gộp 5 bác sĩ vào 1 khung lỗi; **`Phase 2 Champion` (phải)** tách rõ **`patient` (vàng) nằm giường** và **`doctor` (xanh) mặc áo blouse/scrubs**.
![Gallery Ảnh Thật Đa Lớp](visualizations/merged_yolo26_test_gallery_real.jpg)

### 3c. Môi Trường Mô Phỏng Godot (Kiểm tra 17 lớp thiết bị & người)
Giữ trọn khả năng nhận diện xe lăn, giường bệnh, cáng cứu thương, cọc truyền dịch, máy monitor, thùng rác y tế, ghế chờ...
![Gallery Sim Godot](visualizations/merged_yolo26_test_gallery_sim.jpg)

![Chi tiết 17 lớp Sim Test](visualizations/merged_yolo26_per_class_17.png)

---

## 4. Pipeline Dữ Liệu Sạch & Kiểm Toán Nhãn (Chống Rò Rỉ Tuyệt Đối)

### 4a. Cách ghép & tách chống rò rỉ (`data/hospital_merged_yolo26_v2/`)
Dữ liệu Public trên HuggingFace (`Hale485/hospital-doctor-nurse-yolo26`) có bản tăng cường `.rf.*` và các khung hình trích từ cùng video/camera lặp qua lại giữa `train/valid/test` gốc. Pipeline tự động:
1. **Gom cụm nguyên tử (`Union-Find`)**: gộp các ảnh chung gốc `base_stem`, chung video/camera (`d1..d5`, `_mp4`, cùng phút `screenshot`/`vlcsnap`), chung `SHA-256` hoặc độ giống hình học **`dHash <= 8`**.
2. **Chia theo cụm** (`~70/15/15` cho bộ đa lớp, tách video `d2` của `doctor_v2` chỉ vào `val` để không làm thiên lệch `test`, và giữ nguyên **`Test_V1_Frozen` = 926 ảnh** bất biến giữa Phase 1 & Phase 2).
3. **Kiểm toán bằng mã tự động (`dataset_audit_report.json`)**:
   - **Phase 1 (`v1`)**: `4,247 train` (`3,715 sim + 532 pub`) | `709 val` | `926 test` — **`0` trùng lặp SHA-256, `0` rò rỉ dHash**.
   - **Phase 2 (`v2`)**: `4,397 train` (`3,715 sim + 682 pub`: **851 `patient` + 1,091 `doctor`** cân bằng) | `750 val` (`655 sim + 95 pub`) | `926 test` (`Test_V1_Frozen` khớp SHA-256 100%) | `27 test_patient_cctv` (41 `patient` boxes) — **`0` trùng lặp SHA-256 & `0` rò rỉ dHash trên cả 10 cặp tập**.

### 4b. Phát hiện quan trọng khi Spot-check 2 bộ mới ở Phase 2
Trước khi train Phase 2, quá trình soi mẫu bằng mắt (`new_patient_datasets_label_spotcheck.jpg`) phát hiện:
- **`hospital_person_filtered_patient` (226 ảnh, 542 box `patient`)**: Ảnh hành lang/phòng bệnh viện Việt Nam sạch $\rightarrow$ **ĐƯA VÀO TRAIN/VAL/TEST_PATIENT_CCTV** sau khi tách cụm `vlcsnap` + `dHash <= 8` (tránh luôn 2 cụm `C00`, `C07` có `dHash` chạm ngưỡng với ảnh nền `v1`).
- **`giam_sat_benh_vien_filtered_patient` (119 ảnh, 359 box, 4 camera `cam_6..9`)**: **60–70% box gắn nhãn `patient` thực chất là bác sĩ/y tá áo blouse trắng ngồi bàn khám** (cộng thêm lỗi 4/4 camera rò rỉ chéo train/val/test gốc). $\rightarrow$ **LOẠI HOÀN TOÀN khỏi `train` & `val`** để không làm model học nhầm bác sĩ thành bệnh nhân; chỉ cô lập làm lát cắt external (`test_cctv_person_external`, đo lớp `person`, Champion đạt `30.25%` tăng từ `7.53%` của `v7-Boost`).

![Spot check 2 bộ Patient mới](visualizations/new_patient_datasets_label_spotcheck.jpg)

![Kiểm tra nhãn sạch hospital_person v2 (Val & Test CCTV)](visualizations/v2_hp_val_test_spotcheck.jpg)

---

## 5. Quá Trình Thử Nghiệm & Chọn Model (100% Trên Tập `Val`, Không Chạm `Test`)

Để giải quyết vấn đề ảnh Public **không gắn nhãn 15 thiết bị** (nếu train thường, model bị phạt "báo sai" khi thấy ghế/giường trong ảnh thật $\rightarrow$ quên thiết bị), pipeline dùng **4-Tier Domain-Masked `E2ELoss`**:
- `sim_*`: tính loss đủ `0..16` (17 lớp)
- `pub_h2_*`, `pub_pd_*`: chỉ tính loss `0..1` (`patient`, `doctor`), **tắt gradient lớp `2..16`**
- `pub_dv2_*`: chỉ tính loss `1` (`doctor`), bảo vệ `patient` & `2..16`
- `pub_hp_*`: chỉ tính loss `0` (`patient`), bảo vệ **`1: doctor`** lẫn **`2..16`**

| Thử nghiệm | Tập dữ liệu | Khởi điểm | Chiến lược | `val_real_2cls` (mAP50 / 50-95) | `val_real_patient` (mAP50 / 50-95) | `val_sim_17cls` (mAP50 / 50-95) | Composite Val Score | Quyết định trên `Val` |
|---|---|---|---|---:|---:|---:|---:|---|
| `v6` baseline | `v1` | — | Sim only | 3.27% / 0.97% | — | 95.26% / 69.97% | 35.470 | Baseline |
| `v7-Boost` baseline | `v1` / `v2` | — | Sim only | 7.72% / 2.33% | 16.24% / 4.10% | 95.60% / 71.28% | 36.780 / 37.248 | Chọn làm gốc train |
| `E1_replay_unmasked_1x` | `v1 (1x)` | `v7-Boost` | Replay thường | 61.44% / 30.02% | — | 95.73% / 72.42% | 51.220 | Đạt Guardrail |
| `E2_replay_masked_1x` | `v1 (1x)` | `v7-Boost` | 2-tier Mask, lr=5e-4 | 56.59% / 30.50% | — | **96.15% / 72.54%** | 51.520 | Sim sạch hơn E1 |
| **`E3_pub2x_masked_lr8e4`** | **`v1 (pub2x)`** | `v7-Boost` | Mask + `pub2x` + lr=8e-4 | **72.39% / 36.28%** | 24.63% / 11.52% (`val_v2`) | 95.82% / 72.61% | **54.445** (`48.235` trên `v2`) | **Phase 1 Winner** |
| **`E4_v2_pub2x_4tier_lr8e4`** | **`v2 (pub2x)`** | `v7-Boost` | **4-Tier Mask + joint train** | **69.74% / 35.40%** | **92.19% / 53.15%** | 95.44% / 71.98% | **58.127** | **Phase 2 Champion** |
| `E5_v2_warm_from_phase1` | `v2 (pub2x)` | `E3 (P1)` | Warm-start từ E3, lr=3e-4 | 67.50% / 32.77% | 90.40% / 51.36% | 95.54% / **73.09%** | 57.578 | Kém hơn `E4` (-0.55) |

![Quá trình Validation E1-E5](visualizations/merged_yolo26_val_ab_training.png)

> **Tại sao `E4` (train đồng thời từ `v7-Boost`) thắng `E5` (train nối tiếp từ `E3`)?**
> Ở `E3` (Phase 1), số mẫu `doctor` thật nhiều gấp ~3 lần `patient`, nên `E3` có thói quen gán nhầm người trên CCTV thành `doctor`. Khi train đồng thời từ gốc `v7-Boost` với tỷ lệ cân bằng của `v2` (`851 patient` vs `1,091 doctor`), `E4` học ranh giới hai lớp từ đầu sạch hơn nên thắng `E5` trên cả `val_real_2cls` lẫn `val_real_patient`.

---

## 6. Lưu Ý Triển Khai Thực Tế & Checkpoint Bàn Giao

- **Checkpoint tốt nhất hiện tại (Phase 2 Champion):**
  `models/yolo26n_hospital_merged_v2/yolo26n_hospital_merged_v2_best.pt` (sao chép từ `experiments/runs/train_hospital_merged/E4_v2_pub2x_4tier_lr8e4/weights/best_composite.pt`, Epoch 16, `2.39M` tham số, `6.64 ms / 128.7 FPS` tại `imgsz=640`).
- **HTML Dashboard tương tác (mở trực tiếp trên trình duyệt):** [hospital_merged_report.html](hospital_merged_report.html)
- **Companion Spec (chuẩn `docs/`):** [EXP_01_YOLO26_SIM_REAL_MERGED.md](../../docs/experiments/EXP_01_YOLO26_SIM_REAL_MERGED.md)
- **Created:** `2026-12-13T16:14:00+07:00` · **Last Updated:** `2026-12-13T17:55:00+07:00`
- **Lưu ý thực chiến cho Robot:** Trên ảnh camera ngoài đời thật chưa được gán nhãn thiết bị, đôi khi các lớp thiết bị mô phỏng (`2..16`) có thể bật nhầm hộp ở ngưỡng thấp (~`0.41`–`0.49` như thấy ở góc hành lang trong gallery CCTV) vì ảnh Public được mask gradient các lớp đó. Khi triển khai robot ở hành lang thực tế, nên nâng ngưỡng `conf` riêng cho nhóm thiết bị (ví dụ `0.55`–`0.65`) hoặc dùng model 2-lớp/hậu kiểm vùng nếu chưa bổ sung nhãn thật cho thiết bị y tế.
