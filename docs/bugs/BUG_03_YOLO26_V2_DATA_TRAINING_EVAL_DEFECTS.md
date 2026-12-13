# YOLO26n v2 (`E4`) Data, Training, Initialization & Evaluation Defects — Bug Report

`[STATUS: RESOLVED]`

- **Motivation/Background**: Sau khi nghiệm thu mô hình hợp nhất Phase 2 (`E4_v2_pub2x_4tier_lr8e4` / `models/yolo26n_hospital_merged_v2/`), việc kiểm tra định tính và rà soát sâu dữ liệu, checkpoint và bộ đánh giá phát hiện nhiều khuyết tật nghiêm trọng khiến kết quả thực tế bị méo mó: ảo giác thiết bị y tế trên hành lang thật, nhận diện sai vai trò nhân viên y tế, dữ liệu nhiễm nhiễu muối tiêu/polygon hỏng và quy trình dừng sớm sai lệch.
- **Purpose**: Liệt kê đầy đủ **15 lỗi cụ thể** thuộc 5 nhóm (Dữ liệu, Khởi tạo & Hàm mất mát, Huấn luyện & Early Stop, Đánh giá, Tương thích Colab/CUDA) cùng phân tích nguyên nhân gốc (5-Whys), giải pháp triệt để trong `v3` và bằng chứng kiểm thử hồi quy.
- **Overview Pipeline**: Kiểm toán dữ liệu gốc (`hospital_doctor_nurse_yolo26` + Sim) → phân tích checkpoint `E4` & `v7-Boost` → vá toàn diện qua chuỗi `build_merged_hospital_dataset.py --version v3`, `semantic_init.py`, `finetune_hospital_merged.py`, `eval_hospital_merged.py`, `detector.py` → xác minh qua `pytest` & `v3` integrity audit.
- **Detailed Plan**: §1 Danh mục 15 Lỗi & Triệu chứng; §2 Phân tích Nguyên nhân Gốc (5-Whys); §3 Giải pháp Khắc phục trong `v3`; §4 Bằng chứng Kiểm thử Hồi quy; §5 Tài liệu Liên quan.
- **References**: [`agents/templates/BUG_TEMPLATE.md`](../../agents/templates/BUG_TEMPLATE.md), [`scripts/data_pipeline/build_merged_hospital_dataset.py`](../../scripts/data_pipeline/build_merged_hospital_dataset.py), [`scripts/train/finetune_hospital_merged.py`](../../scripts/train/finetune_hospital_merged.py), [`scripts/train/semantic_init.py`](../../scripts/train/semantic_init.py), [`scripts/eval/eval_hospital_merged.py`](../../scripts/eval/eval_hospital_merged.py).
- **Created**: 2026-12-13T18:40:00+07:00
- **Last Updated**: 2026-12-13T18:40:00+07:00

---

## Metadata

- **Bug ID**: `BUG-03`
- **Title**: Systemic Data Noise, Domain-Mask Hallucinations, Premature Stopping & CUDA Portability Defects in YOLO26n v2 (`E4`)
- **Status**: Resolved (Fixed in `v3` codebase; ready for clean Colab retraining)
- **Severity**: Critical
- **Category**: Data Pipeline / Training / Evaluation / Deployment Portability
- **Target Component**: [`build_merged_hospital_dataset.py`](../../scripts/data_pipeline/build_merged_hospital_dataset.py), [`finetune_hospital_merged.py`](../../scripts/train/finetune_hospital_merged.py), [`semantic_init.py`](../../scripts/train/semantic_init.py), [`eval_hospital_merged.py`](../../scripts/eval/eval_hospital_merged.py), [`sim_vision/python/detector.py`](../../sim_vision/python/detector.py)

---

## 1. Danh mục 15 Lỗi Cụ Thể Được Phát Hiện

### A. Lỗi Dữ liệu & Nhãn (Bugs 1–6)
1. **Nhiễu nhãn vai trò trong `hospital_person_filtered_patient` (226 ảnh)**: Toàn bộ người trong khung hình (điều dưỡng mặc đồ tím, nhân viên đeo thẻ, bác sĩ áo blouse) bị gán nhãn chung là `0: patient`.
2. **Bẫy bỏ sót nhân viên áo xanh trong `doctor_v2_filtered_doctor` (313 ảnh, ~1 box/ảnh)**: Chỉ đóng khung 1 bác sĩ áo trắng nhưng bỏ trống bác sĩ/điều dưỡng mặc đồ xanh (`scrubs`) trong cùng khung hình; khi bật loss lớp `1: doctor`, mô hình bị phạt nếu phát hiện nhân viên mặc scrubs.
3. **Ảnh tăng cường Roboflow dính nhiễu hạt muối-tiêu & viền đen xoay**: `100/199` ảnh ở `patient_doctor` (`84/85` gốc có bản sạch thay thế) và `9/503` ảnh ở `hospital2` mang nhiễu nặng `.rf.`; bản `v1` từng đưa `73` bản nhiễu vào `train` và `6` bản vào `val`.
4. **Cắt cụt 95 nhãn polygon trong `giam_sat` (`95/359` dòng)**: Hàm `_clean_and_copy_pair()` trước đây chỉ kiểm tra `len(parts) < 5`, làm 95 đa giác segmentation (47–73 tọa độ) bị cắt thành 4 số đầu `(xc, yc, w, h)` sai hoàn toàn vị trí bbox.
5. **Gom cụm xuyên nguồn chưa triệt để & bbox trùng nội ảnh**: Tồn tại `1` cụm `dHash <= 8` xuyên thư mục giữa `hospital2` và `patient_doctor`, cùng `2` box trùng lặp trong cùng một ảnh.
6. **Mất cân bằng miền & lớp (`v1`)**: Tập `val` có `87.3%` ảnh Sim; lớp `patient` bị áp đảo `1:2.55` so với `doctor` trong tập `train`.

### B. Lỗi Khởi tạo & Hàm mất mát (Bugs 7–8)
7. **Ảo giác thiết bị y tế trên ảnh thật (`Equipment Hallucinations`)**: Khi che loss các lớp `2..16` trên toàn bộ ảnh `pub_*` đồng thời khởi tạo từ `v7-Boost`, mô hình không bị phạt khi đoán nhầm thiết bị trên nền thật — kiểm chứng ở `conf=0.25` trên `v2_best` ghi nhận `6/42` ảnh `v2_test_real`, `16/95` ảnh `v2_val_real` và `5/27` ảnh `v2_test_patient_cctv` báo nhầm `hospital_bed`/`medical_waste_bin`/`wheelchair`/`pccc_station`/`hospital_chair`.
8. **Khởi tạo sai từ `v7-Boost` & Ultralytics `cls_remap` truyền `0/17` hàng**: `v7-Boost` (`imgsz=800`) bị suy thoái nặng nhận diện người thật (`22.42%` mAP@50, `5.18%` mAP50-95 trên `person_unified` so với `76.41%` / `49.81%` của `yolo26n.pt` gốc). Mặt khác, nạp thẳng `yolo26n.pt` (80 lớp COCO) sang schema 17 lớp bệnh viện khiến `cls_remap=True` mặc định khớp `0/17` hàng do khác tên (`person != patient`), dù `DetectionModel.load()` vẫn giữ `c3=80` ở các conv ẩn của `cv3` và `one2one_cv3` (`696/708` tensor tương thích).

### C. Lỗi Vòng lặp Huấn luyện & Checkpoint (Bugs 9–12)
9. **Checkpoint `26.13 MB` chưa strip optimizer**: `best_composite.pt` và `yolo26n_hospital_merged_v2_best.pt` sao chép `last.pt` chứa nguyên `optimizer` state, `scaler`, `model=None` và `ema` FP16.
10. **Ghi trùng `epoch: 17` & dừng sớm tại Epoch 16**: `final_eval()` của Ultralytics kích hoạt lại `on_fit_epoch_end` với `epoch+1`, làm `E4` ghi lặp `epoch: 17` trong `val_selection_summary.json` và dừng sớm khi `best_epoch == 16` chưa đạt trần hội tụ.
11. **Đứt gãy tín hiệu `val` / `early stop`**: `best.pt` và bộ đếm `patience` mặc định của Ultralytics theo dõi `val/images` không che domain-mask, trong khi `Composite Val Score` không cập nhật `trainer.stop = True`.
12. **Tham số ngầm định gây nhiễu & log quá thưa (7 trường)**: `erasing=0.4`, `auto_augment=randaugment`, `seed=0` ngầm kích hoạt và không ghi nhận gradient norm, domain BCE, o2m/o2o hay breakdown theo kích thước.

### D. Lỗi Đánh giá & Runtime Portability (Bugs 13–15)
13. **Điểm mù đánh giá (`allowed_pred_classes={0, 1}` / `{0}`)**: Lọc bỏ dự đoán lớp thiết bị khi chấm `real_2class` và `test_patient_cctv_strict` che giấu toàn bộ báo nhầm thiết bị — khi mở toàn bộ 17 lớp trên `test_patient_cctv`, Precision tụt từ `92.31%` (`3` FP) xuống `80.00%` (`9` FP).
14. **Công thức `macro_f1` & `detector.py` mặc định bản `v6`**: `evaluate_slice()` trước đây tính `macro_f1` từ `macro_p` và `macro_r` thay vì trung bình `f1_arr` từng lớp; `sim_vision/python/detector.py` vẫn mặc định trỏ tới `v6_best`.
15. **Lỗi tương thích Google Colab / CUDA**: `device="auto"` trong `finetune_hospital_merged.py` và `eval_hospital_merged.py` chỉ kiểm tra `mps` (rơi về CPU trên máy NVIDIA CUDA!), `workers=0` cố định làm nghẽn DataLoader GPU, và chưa tự động tải `Hale485/hospital-doctor-nurse-yolo26`.

---

## 2. Root Cause Analysis (5-Whys)

1. **Tại sao mô hình v2 vừa báo nhầm thiết bị trên ảnh thật, vừa yếu với nhân viên mặc đồ xanh dương và nhiễu ảnh?**
   → Vì nguồn công khai chứa nhãn mâu thuẫn (`hospital_person` đánh mọi người thành `patient`, `doctor_v2` bỏ sót nhân viên mặc scrubs, `.rf.` mang nhiễu hạt nặng) được gộp trực tiếp vào tập `train`/`val`, kết hợp khởi tạo từ `v7-Boost` đã mất tri thức COCO gốc.
2. **Tại sao lỗi không bị chặn ở bước chọn mô hình & đánh giá?**
   → Vì vòng chọn model (`Composite Val Score`) tách rời khỏi `trainer.stop`, đánh giá 2-lớp lại lọc `allowed_pred_classes={0,1}` làm vô hình các ảo giác lớp `2..16`, và `evaluate_val_slices_fast` không kiểm tra F1 không lọc 17 lớp.
3. **Tại sao checkpoint bị dừng sớm, phình `26.13 MB` và ghi sai log?**
   → Vì dùng trực tiếp callback của Ultralytics without guard trùng `epoch`, copy `last.pt` thay vì gọi `strip_optimizer()`, và để nguyên `patience` mặc định của Ultralytics song song với `Composite Val Score`.

---

## 3. Giải Pháp & Khắc Phục Trong `v3`

- **Làm sạch & thống nhất dữ liệu `v3` ([`build_merged_hospital_dataset.py`](../../scripts/data_pipeline/build_merged_hospital_dataset.py))**:
  - Giữ duy nhất nguồn 2-lớp sạch (`hospital2` + `patient_doctor`) cùng 5,254 ảnh Godot Sim; loại hoàn toàn `doctor_v2`, `hospital_person` và `giam_sat` khỏi `train`/`val`, cách ly `hospital_person` (`226` ảnh) và `giam_sat` (`119` ảnh) làm benchmark CCTV ngoại vi.
  - Sửa toàn bộ `95` polygon → bbox, khử `2` box trùng IoU ≥ 0.90, lọc bỏ `73` bản `.rf.` muối-tiêu/viền đen ở `train`, khóa chặt `Test_V1_Frozen` (`926` ảnh) theo cụm nguyên tử xuyên thư mục, tạo `lists/train_v3_balanced.txt` (`4x` patient-only, `3x` mixed, `1x` doctor-only).
  - Thêm bộ tải `Hale485/hospital-doctor-nurse-yolo26` (`snapshot_download` + REST fallback) để chạy độc lập trên Colab.
- **Khởi tạo từ COCO gốc + Semantic Head Init ([`semantic_init.py`](../../scripts/train/semantic_init.py))**:
  - Train thẳng từ `models/yolo26n/yolo26n.pt` (COCO), copy hàng trọng số/bias từ COCO `person → patient & doctor`, `bed → hospital_bed`, `0.70*chair + 0.15*couch + 0.15*bench → hospital_chair` cho cả `cv3` và `one2one_cv3`.
- **Huấn luyện `100 epochs`, `val`-only Early Stop & Telemetry toàn diện ([`finetune_hospital_merged.py`](../../scripts/train/finetune_hospital_merged.py))**:
  - Dùng `HospitalMergedTrainer` + `InstrumentedDomainMaskedE2ELoss` theo dõi song song `o2m`/`o2o`, domain BCE (`sim` vs `pub`), pre-clip gradient L2 norm, weight delta, memory CUDA/MPS/RSS.
  - Đánh giá mỗi epoch (`eval_interval=1`) trên `val` (gồm `val_real_all17_unfiltered` để phạt FP thiết bị), điều khiển `trainer.stop = True` với `patience=15`, `warmup_min_epoch=15`, lưu checkpoint bằng `strip_optimizer()`, tắt `erasing=0.0` & `auto_augment=None`, hỗ trợ đầy đủ GPU CUDA/Colab.
- **Đánh giá trung thực, Val Calibration & Single-Shot Guard ([`eval_hospital_merged.py`](../../scripts/eval/eval_hospital_merged.py))**:
  - Sửa `macro_f1`, thêm lát cắt `real_all17_unfiltered`, `compute_extended_diagnostics` (S/M/L buckets, conf/IoU sweep, ECE, 18×18 confusion matrix, error taxonomy), `calibrate_thresholds_on_val`, `--onnx-model` parity, `--require-train-finished` + SHA-256 Frozen Test lock.
- **Runtime & Colab Portability ([`detector.py`](../../sim_vision/python/detector.py), [`finetune_yolo26_v3_colab.ipynb`](../../notebooks/finetune_yolo26_v3_colab.ipynb))**:
  - `detector.py` tự hỗ trợ CUDA `"0"` / MPS / CPU, ưu tiên `models/yolo26n_hospital_merged_v3/yolo26n_hospital_merged_v3_best.pt` với fallback về `v6_best`, hỗ trợ tham số `equip_conf`.

---

## 4. Verification Evidence

### 4.1 Dựng & Kiểm toán Bộ Dữ Liệu `v3`
```bash
/Users/hoangtuan/.venv-lac-3d/bin/python scripts/data_pipeline/build_merged_hospital_dataset.py --skip-download --version v3
```
Kết quả thực đo:
- `train`: `4129` imgs (`sim=3715`, `pub=414`) | `11898` boxes
- `val`: `694` imgs (`sim=655`, `pub=39`) | `2069` boxes
- `test` (`Test_V1_Frozen`): `926` imgs (`sim=884`, `pub=42`) | `3209` boxes
- `test_hospital_person_cctv_external`: `226` imgs (`542` boxes) · `test_giam_sat_cctv_external`: `119` imgs (`358` boxes)
- `Cleaning stats`: `{'duplicate_boxes_removed': 2, 'polygons_converted': 95}`, `73` noisy `.rf.` copies dropped, `SHA-256 overlaps = 0`, `Cross-split dHash leaks = 0`, `Audit passed: True`.

### 4.2 Kiểm thử Đơn vị (Unit & Integration Smoke Tests)
```bash
/Users/hoangtuan/.venv-lac-3d/bin/python -m pytest sim_vision/python/tests/test_detector.py -v
# -> 6 passed in 0.01s

/Users/hoangtuan/.venv-lac-3d/bin/python -m pytest tests/test_merged_pipeline.py tests/test_camera_vision_model.py -v
# -> 20 passed in 3.02s (gồm test_clean_and_copy_pair_polygon_conversion_and_box_dedup,
#    test_is_noisy_rf_artifact_and_v3_split_excludes_traps, test_semantic_coco_head_init_transfers_person_bed_chair,
#    test_instrumented_e2e_loss_tracks_o2m_o2o_and_domain_telemetry,
#    test_eval_slice_diagnostics_and_single_shot_guard,
#    test_ultralytics_cfg_and_generate_v3_viz_smoke,
#    test_colab_notebook_valid_json_and_detector_v3_resolution)
```
