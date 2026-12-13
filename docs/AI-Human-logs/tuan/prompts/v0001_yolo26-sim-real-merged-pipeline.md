# Prompt Log — v0001_yolo26-sim-real-merged-pipeline

- **Ngày giờ:** 2026-12-13 11:48:40 +07:00
- **Người thực hiện:** Tuấn (`hoangtuan`) & AI Agent
- **Trạng thái Gate:** CLOSED / ACCEPTED (Đã hoàn tất Phase 1 & 2, chốt `D-075..D-079`, chuẩn hóa config & commit/push nhánh `feat/yolo26-sim-real-merged`)

---

## 1. Thư mục làm việc (Working Context)
- **Máy thực thi:** macOS Apple M4 (16 GB RAM, MPS available)
- **Nhánh Git & Worktree:** `feat/yolo26-sim-real-merged` (tách từ `feat/render-npc-lac` @ `bdb50c35`) · `/Users/quangmanh/Project/Data-Science-Major-Project`
- **Python Environment:** `/Users/hoangtuan/.venv-lac-3d/bin/python` (`torch 2.15.0`, `ultralytics 8.4.233`, `pytest 9.2.0`, `huggingface_hub 2.7.0`)

---

## 2. Raw Prompts & Quyết Định Của Kỹ Sư (Nguyên văn)

### Lượt 1 — Tải bộ dữ liệu Public
```text
https://huggingface.co/datasets/Hale485/hospital-doctor-nurse-yolo26 tải bộ data này về và lưu trữ nó trong folder data đi đặt tên gợi nhớ tốt tí nhé
```

### Lượt 2 & 3 — Kiểm toán dữ liệu & kiểm tra class `patient`
```text
kiểm tra chi tiết cho tôi xem tổng quan chi tiết bộ data nhwu nào bao nhiêu box - class
```
```text
không có cái nào có patient à ?
```

### Lượt 4 — Tải lại bản cập nhật mới (schema 17 lớp, đã bổ sung `patient`)
```text
https://huggingface.co/datasets/Hale485/hospital-doctor-nurse-yolo26 đã có điều chỉnh xóa đi và tải lại
```

### Lượt 5 — Yêu cầu thiết kế pipeline 4 bước (`/plan`)
```text
/plan 1. chia train/val/test cho public rồi merge với train/val/test của data hospital env (cẩn thận cái chia và merge này, tham khảo ý kiến AI) -> 1 bộ train/val/test cuối
2. dùng model yolov26 pretrained đánh giá trên test -> ra số liệu (baseline pretrained)
3. dùng model finetuned yolov26 hospital hiện có, đánh giá trên test -> ra số liệu (baseline finetune)
4. finetune tiếp  yolov26 hospital, đánh giá trên test -> ra số liệu ? có tốt ?, nhớ đừng leak data test (vd, không tunning Hyperparamters bằng kết quả test, dùng val, ...) suggest cho tôi đi
```

### Lượt 6 — Phỏng vấn chốt 5 quyết định thiết kế (`/grill-me`)
1. **Dữ liệu Hospital Env & Checkpoint gốc:** Tải `ManhQuangAI/data-vision-robot-godot` làm Hospital Env, đánh giá cả `v6` (local) + `v7-Boost` (HF) ở Bước 3, và finetune tiếp từ bản tốt hơn ở Bước 4 (chọn checkpoint gốc dựa trên `val`, không dựa vào `test`).
2. **Baseline Pretrained (Bước 2) & Độ phân giải:** Chỉ đánh giá `yolo26n.pt` (cùng kiến trúc Nano 2.39M params) tại `imgsz=640` (và thêm `imgsz=800` nếu v7-Boost dùng 800).
3. **Chiến lược chia Public Data (Bước 1):** Group-stratified split 70/15/15 cho `hospital2` + `patient_doctor` theo cụm chống leak (`Base stem + Video prefix + dHash <= 8`); `val`/`test` giữ đúng 1 ảnh sạch/cụm; `doctor_v2` chỉ lấy mẫu keyframe đa dạng (~15 ảnh/video) vào `train` & `val` (không vào `test`).
4. **Chống quên 15 lớp thiết bị (Bước 4):** So sánh A/B trên `val` giữa `E1` (Replay chuẩn) và `E2` (Replay + Domain-Masked `E2ELoss`: chỉ tính BCE loss lớp `0..1` cho ảnh `pub_*`), chọn model thắng trên `val`.
5. **Phạm vi thực thi:** Thực thi trọn gói cả 4 bước trực tiếp trên Apple M4 MPS tại máy này.

### Lượt 7 & 8 — Tách branch, ghi log & thực thi hoàn chỉnh (`/plan` + `/goal`)
```text
/plan tạo tách bracnh mới và nhớ take note ghi chú đống prompt log quyết định để follow up nhé
```
```text
/goal thực thi hoàn chỉnh xong giúp tôi review -> đạt đủ yêu cầu thì cho tôi các bản report chi tiết viết theo style dễ hiểu nhất có thể và trực quan + gọn gàng
```

### Lượt 9, 10 & 11 — Tích hợp 2 bộ `patient` mới trên HuggingFace (`Phase 2`)
```text
/plan https://huggingface.co/datasets/Hale485/hospital-doctor-nurse-yolo26/tree/main vừa up thêm 2 bộ data tôi nên làm gì lúc này ?
```
```text
/grill-me 2 bộ này được update sau nên xử lí như nào là tốt nhất ?
```
```text
/goal chốt nhé tương tự phase 1 review đánh giá -> sửa đổi -> hoàn thiện r mới tổng kết report cho tôi yêu cầu report trự quan đơn giản nhất từ ngữ có thể đọc vào nắm đc ngay kết quả là được
```
**Quyết định Phase 2 đã thống nhất:**
1. Hoàn tất `E3` trên `v1` & chấm **1 lần** `Test_V1_Frozen` (926 ảnh) để khóa mốc đối chứng 3 bộ Public.
2. Giữ nguyên **100% `Test_V1_Frozen`** sang `v2`; sau khi spot-check `new_patient_datasets_label_spotcheck.jpg`, **nhận `hospital_person_filtered_patient` (226 ảnh sạch)** chia theo cụm phút `vlcsnap` + `dHash <= 8` (`train / val / test_patient_cctv`) và **loại `giam_sat_benh_vien_filtered_patient` khỏi train/val** (vì 60–70% bác sĩ áo blouse bị gắn nhầm nhãn `patient` + lộ 4/4 camera), chỉ dùng làm external person test (`test_cctv_person_external`).
3. Nâng cấp **4-Tier Domain-Masked `E2ELoss`**: `sim_*` (`0..16`), `pub_h2_*`/`pub_pd_*` (`0..1`), `pub_dv2_*` (`1`), `pub_hp_*`/`pub_gs_*` (`0` only).
4. Chạy `E4` (từ `v7-Boost` trên `v2`) và `E5` (warm-start từ `E3`), chọn Champion trên `val_v2`, chấm 1 lần duy nhất trên các tập Test đóng băng và xuất báo cáo trực quan đơn giản nhất.

### Lượt 12 — Chốt quyết định, đóng gói & commit/push (`/plan`)
```text
/plan commit và chốt hết đi nhé
```
```text
/plan ok commit + push
```

### Lượt 13 — Nhúng đủ biểu đồ trực tiếp vào báo cáo (`/plan`)
```text
các biểu đồ thì đưa vào report luôn để tôi dễ follow up hơn trực quan
```
```text
/plan oke
```

### Lượt 14 & 15 — Tổng kết quy mô dữ liệu & thêm 3 chart phân tích sâu Real↔Sim vào report
```text
tổng kết quy mô lần train này dữ liệu như nào đã làm các cái gì đưa hết vào các bản report .md cho tôi để tôi nắm
```
```text
tổng kết 1 vài điểm đáng chú ý sau khi finetune cho tôi 1 số chart để nắm được trên cả real và sim nữa vì trong các chart hiện tại nó chưa cụ thể lắm
```
```text
cho tôi bản hmtl report đơn giản trực quan dễ hiểu nhất có thể để xem nắm luôn kết quả đi
```
```text
khi tôi tải về bị mất các ảnh tìm cách đưa thẳng vào luôn để tải html về là có sẵn
```
```text
vẽ tôi biểu đồ phân bố split data + take note chi tiết nhé
```
```text
còn bộ sim đâu ? trình bày nó luôn trong đấy đi
```
```text
ảnh sim gdot vs tỷ lệ train cột 2, ko thấy thông số val test, để tập real 1 bên
```

---

## 3. Quy trình thực thi của Agent (Agent Workflow)
- [x] Tách nhánh `feat/yolo26-sim-real-merged` & cập nhật `.gitignore`
- [x] Tải `yolo26n.pt` pretrained (COCO 80 lớp) về `models/yolo26n/yolo26n.pt`
- [x] Viết pipeline chia/merge chống rò rỉ `v1` & `v2` (`scripts/data_pipeline/build_merged_hospital_dataset.py`)
- [x] Viết evaluator đa lát cắt (`scripts/eval/eval_hospital_merged.py`, đã sửa lỗi thứ tự `collapse_to_zero` trong `person_unified`) & script train 4-Tier Domain-Masked `E2ELoss` (`scripts/train/finetune_hospital_merged.py`)
- [x] Viết & chạy unit tests (`tests/test_merged_pipeline.py` — **7/7 PASSED**)
- [x] Phase 1: Hoàn tất tải `ManhQuangAI/data-vision-robot-godot`, build & audit `v1` (0 trùng lặp), chạy `E1`/`E2`/`E3`, chọn `E3` (`Composite=54.445`) & chấm single-shot `Test_V1_Frozen`
- [x] Phase 2 Data Review: Spot-check 2 bộ mới (`new_patient_datasets_label_spotcheck.jpg`), loại `giam_sat_benh_vien` khỏi train/val, build & audit `v2` (`0` SHA-256 & `0` dHash leaks trên toàn bộ 10 cặp split, `Test_V1_Frozen` SHA-256 100% khớp `v1`)
- [x] Phase 2 Training & Selection: Chạy `E4` (`58.127`) và `E5` (`57.578`), chọn `E4` (`E4_v2_pub2x_4tier_lr8e4`, Epoch 16) làm Champion trên `val_v2`
- [x] Đánh giá single-shot Phase 2 Champion trên `Test_V1_Frozen` + `test_patient_cctv` + `test_cctv_person_external`, sinh toàn bộ biểu đồ, gallery & báo cáo tiếng Việt gọn nhẹ (`experiments/results/hospital_merged_benchmark.md`)
- [x] Cập nhật Decision Log (`docs/AI-Human-logs/Tuan.md`, `D-075..D-079` toàn bộ `accepted`) & Artifact Walkthrough (`walkthrough.md`)
- [x] Chuẩn hóa 12 YAML portable (`configs/hospital_merged*.yaml`), đóng gói Model Card `models/yolo26n_hospital_merged_v2/`, thêm Companion Doc (`docs/experiments/EXP_01_YOLO26_SIM_REAL_MERGED.md`), tạo 3 atomic commits & push `feat/yolo26-sim-real-merged`
- [x] Nhúng đủ 9 biểu đồ & gallery trực quan trực tiếp vào cả [EXP_01_YOLO26_SIM_REAL_MERGED.md](../../../experiments/EXP_01_YOLO26_SIM_REAL_MERGED.md) lẫn [hospital_merged_benchmark.md](../../../../experiments/results/hospital_merged_benchmark.md) và kiểm chứng `0` link ảnh gãy
- [x] Bổ sung mục **Toàn cảnh quy mô dữ liệu (`6,614` ảnh gốc / `19,009` boxes $\rightarrow$ `v1` & `v2`), thời lượng 5 lượt train (`222.14` phút) & 6 hạng mục đã làm** trực tiếp vào các báo cáo `.md` + walkthrough
- [x] Sinh & kiểm tra bằng mắt thêm **3 chart phân tích sâu Real↔Sim** (`merged_yolo26_real_vs_sim_tradeoff.png`, `merged_yolo26_sim_17cls_deepdive.png`, `merged_yolo26_real_sim_pr_and_val4.png`) trong [generate_merged_benchmark_report.py](../../../../scripts/eval/generate_merged_benchmark_report.py), nhúng vào toàn bộ `.md` reports & đồng bộ GitHub
- [x] Sinh **HTML Dashboard tương tác một màn hình** ([hospital_merged_report.html](../../../../experiments/results/hospital_merged_report.html), tự động nhúng sẵn toàn bộ 11 ảnh dạng base64 `5.16 MB` chạy offline 100%)
- [x] Sinh & kiểm tra bằng mắt biểu đồ phân bố Split Data tách bạch 2 bên ([merged_yolo26_data_split_distribution.png](../../../../experiments/results/visualizations/merged_yolo26_data_split_distribution.png)) — `1a` Bên Sim Godot (`3,715` Train / `655` Val / `884` Test) & `1b` Bên Tập Real (`682` [`1,364` `pub2x`] Train / `95` Val / `69` Test [`42` V1 + `27` CCTV] + `119` Ext), cộng tổng `v2` & chi tiết 5 bộ Public — + đồng bộ toàn bộ báo cáo `.md` & HTML

---

## 4. Input (Đầu vào)
- **Public Dataset (5 thư mục tải về `data/hospital_doctor_nurse_yolo26/`):**
  - Phase 1: `hospital2_filtered_doctor_nurse` (503 ảnh), `patient_doctor_filtered_doctor` (199 ảnh), `doctor_v2_filtered_doctor` (313 ảnh) $\rightarrow$ 1.015 ảnh, 2.427 boxes.
  - Phase 2 bổ sung: `hospital_person_filtered_patient` (226 ảnh, 542 box `patient` sạch $\rightarrow$ **đưa vào train/val/test_patient_cctv**) & `giam_sat_benh_vien_filtered_patient` (119 ảnh, 359 box $\rightarrow$ **cô lập hoàn toàn sang external `test_cctv_person_external`** do nhiễm nhãn bác sĩ áo blouse).
- **Hospital Env Dataset (`data/hospital_env_godot_yolo26/`):** `ManhQuangAI/data-vision-robot-godot` — 5.254 ảnh (3.715 train / 655 val / 884 test), 15.681 boxes, 17 lớp.
- **Merged `v2` Dataset (`data/hospital_merged_yolo26_v2/`):** `4.397 train` (3.715 sim + 682 pub: 851 `patient` / 1.091 `doctor`), `750 val`, `926 test` (`Test_V1_Frozen`), `27 test_patient_cctv`, `119 test_cctv_person_external`.
- **Checkpoints gốc:** `models/yolo26n/yolo26n.pt`, `models/yolo26n_hospital_robot_v6_best/yolo26n_hospital_robot_best_map92.6.pt`, `models/yolo26n_hospital_robot_v7_boost/yolo26n_hospital_robot_v7_boost_best.pt`.

---

## 5. Output (Đầu ra)
- **Dataset hợp nhất & Audit:** `data/hospital_merged_yolo26/` (`v1`), `data/hospital_merged_yolo26_v2/` (`v2`, kèm `dataset_audit_report.json` & `test_manifest_sha256.json`), và bộ configs `configs/hospital_merged*.yaml`.
- **Phase 1 Winner Checkpoint:** `experiments/runs/train_hospital_merged/E3_pub2x_masked_lr8e4/weights/best_composite.pt` (Epoch 14).
- **Phase 2 Champion Checkpoint (Khuyên dùng):** `experiments/runs/train_hospital_merged/E4_v2_pub2x_4tier_lr8e4/weights/best_composite.pt` (Epoch 16).
- **Báo cáo & Trực quan hóa:**
  - `docs/experiments/EXP_01_YOLO26_SIM_REAL_MERGED.md` (Companion Doc chuẩn `COMMIT_CONVENTION.md` + `docs/experiments/README.md`)
  - `models/yolo26n_hospital_merged_v2/` (Model Card + weights cục bộ `.pt` ignored bởi `.gitignore`)
  - `experiments/results/hospital_merged_benchmark.md`
  - `experiments/results/visualizations/merged_yolo26_model_comparison.png`
  - `experiments/results/visualizations/merged_yolo26_real_patient_doctor.png`
  - `experiments/results/visualizations/merged_yolo26_per_class_17.png`
  - `experiments/results/visualizations/merged_yolo26_val_ab_training.png`
  - `experiments/results/visualizations/merged_yolo26_test_gallery_{real,sim,patient_cctv}.jpg`
  - `experiments/results/visualizations/new_patient_datasets_label_spotcheck.jpg` & `v2_hp_val_test_spotcheck.jpg`
  - JSONs kết quả: `experiments/results/{baseline_pretrained_yolo26n_640,baseline_hospital_v6_640,baseline_hospital_v7_boost_640,phase1_winner_test_640,phase2_champion_test_640}.json`.

---

## 6. Kết quả định lượng (Quantitative Results & Errors)
- **Unit tests (`pytest tests/test_merged_pipeline.py -v`):** **7/7 PASSED in 0.59s** (cụm chống rò rỉ, 4-tier domain mask, pickle-safe criterion, `collapse_to_zero` slice order, `hospital_person` & `giam_sat` isolation).
- **Dataset Audits (`v1` & `v2`):** `audit_passed = true`, **`0` SHA-256 overlaps, `0` cross-split dHash leaks**, `Test_V1_Frozen` khớp SHA-256 100% giữa `v1` & `v2`.
- **Đối chứng Test Đóng Băng (`imgsz=640`, MPS):**
  - **`Pretrained COCO`**: `real_2class=5.63%`, `real_person_unified=76.41%`, `test_patient_cctv=91.12%` *(1-class person)*, `sim_17class=5.11%`, `P50=7.14 ms (125.1 FPS)`.
  - **`Hospital v6`**: `real_2class=4.39%`, `real_person_unified=9.14%`, `test_patient_cctv=4.88%`, `sim_17class=91.93% / 67.87%`, `P50=6.54 ms (131.8 FPS)`.
  - **`Hospital v7-Boost`**: `real_2class=14.00%`, `real_person_unified=22.42%`, `test_patient_cctv=5.67%`, `sim_17class=90.72% / 65.51%`, `P50=6.62 ms (131.3 FPS)`.
  - **`Phase 1 Winner (E3)`**: `real_2class=61.76%` (`pat=44.22%`, `doc=79.30%`), `real_person_unified=79.88%`, `test_patient_cctv_strict=14.76%` (`uni=79.86%`), `sim_17class=90.26% / 65.96%` (`official=90.52%`), `P50=6.53 ms (129.3 FPS)`.
  - **`Phase 2 Champion (E4)`**: **`real_2class=72.92%`** (`mAP50-95=36.02%`, `F1=73.47%`; `pat=60.76%`, `doc=85.08%`), **`real_person_unified=84.72%`**, **`test_patient_cctv_strict=90.43%`** (`mAP50-95=58.03%`, `F1=90.00%`), `sim_17class=90.09% / 66.29%` (`official=89.54% / 64.58%`), `test_cctv_person_external=30.25%`, **`P50=6.64 ms (128.7 FPS)`**.
- **Lỗi từng gặp & đã khắc phục triệt để trong phiên:**
  1. `init_criterion` monkey-patch với closure gây lỗi pickle khi lưu checkpoint Ultralytics $\rightarrow$ chuyển sang gán `model.criterion` trong `on_train_start` (`pickle-safe`, verified bằng `torch.save`/`torch.load` trong unit test).
  2. `remap_predictions` lọc `allowed_classes={0}` trước `collapse_to_zero={0,1}` làm bỏ sót box `doctor` trong slice `*_person_unified` $\rightarrow$ đảo thứ tự `collapse_to_zero` lên trước và chạy lại đánh giá chuẩn hóa đồng nhất cho toàn bộ mốc.
  3. Nhiễm nhãn áo blouse trắng làm `patient` + lộ 4/4 camera trong `giam_sat_benh_vien` & va chạm `dHash` ở cụm `C00`/`C07` của `hospital_person` $\rightarrow$ loại `giam_sat` khỏi `train`/`val` và ghim cụm chạm ngưỡng về `train`.
