# EXP-02: YOLO26n Clean v3 — Fine-tune Thẳng Từ COCO Gốc + Semantic Init + Val Early Stop

`[STATUS: ACTIVE]`

- **Motivation/Background**: Bản Phase 2 (`v2` / `E4`) tuy cải thiện mAP 2-lớp trên ảnh thật lên `72.92%` nhưng mắc **15 lỗi cấu trúc** (xem [`BUG-03`](../bugs/BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md)): nhiễm dữ liệu nhãn mâu thuẫn (`hospital_person`, `doctor_v2`), `95` polygon bị cắt cụt, ảnh `.rf.` muối-tiêu/viền đen, khởi tạo từ `v7-Boost` đã mất nền tảng người thật COCO, ảo giác thiết bị y tế trên hành lang thật, dừng sớm ở 16 epoch và thiếu tương thích GPU CUDA trên Google Colab.
- **Purpose**: Thống nhất bộ dữ liệu sạch `v3` (`data/hospital_merged_yolo26_v3/`), huấn luyện lại từ đầu từ COCO `models/yolo26n/yolo26n.pt` (tối đa `100` epoch, early stop strictly trên `val`, benchmark `test` đúng 1 lần duy nhất sau finetune), sinh bộ 14 biểu đồ kỹ thuật + giải thích cho người không có ngữ cảnh, và đẩy toàn bộ mã nguồn + Colab notebook lên Git để chạy GPU.
- **Overview Pipeline**: Dựng & kiểm toán `v3` (`0` leak) → Semantic COCO Head Init (`person`, `bed`, `chair`) → `100` epoch với `2-Tier Domain-Masked E2ELoss` & `val`-driven early stop → hiệu chỉnh `equip_conf` trên `val` → đóng gói `.pt`/`.onnx` → benchmark `Test_V1_Frozen` + CCTV ngoại vi 1 lần → Dashboard 14 hình + HTML.
- **Detailed Plan**: §1 So sánh v2 vs v3; §2 Kiến trúc Bộ dữ liệu v3; §3 Quy trình Huấn luyện & Telemetry; §4 Đánh giá Single-Shot & Calibration; §5 Bộ Trực quan hóa Hai Đối tượng (Tier A & Tier B); §6 Trạng thái Thực thi & Hướng dẫn Chạy trên Colab GPU.
- **References**:
  - [`BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md`](../bugs/BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md)
  - [`EXP_01_YOLO26_SIM_REAL_MERGED.md`](EXP_01_YOLO26_SIM_REAL_MERGED.md)
  - [`notebooks/finetune_yolo26_v3_colab.ipynb`](../../notebooks/finetune_yolo26_v3_colab.ipynb)
  - [`scripts/data_pipeline/build_merged_hospital_dataset.py`](../../scripts/data_pipeline/build_merged_hospital_dataset.py)
  - [`scripts/train/finetune_hospital_merged.py`](../../scripts/train/finetune_hospital_merged.py)
  - [`scripts/train/semantic_init.py`](../../scripts/train/semantic_init.py)
  - [`scripts/eval/eval_hospital_merged.py`](../../scripts/eval/eval_hospital_merged.py)
  - [`scripts/eval/generate_v3_report_and_viz.py`](../../scripts/eval/generate_v3_report_and_viz.py)
- **Created**: 2026-12-13T18:40:00+07:00
- **Last Updated**: 2026-12-13T22:35:00+07:00

---

## 1. Bảng Đối Chiếu Thiết Kế: `v2 (E4)` vs `v3 (Clean-From-COCO)`

| Trục thiết kế | `v2 / E4` (Hỏng — Superseded) | `v3` (Clean Pipeline) |
|---|---|---|
| **Checkpoint khởi tạo** | `v7-Boost` (`person_unified=22.42%` mAP50) | `models/yolo26n/yolo26n.pt` gốc (`76.41%` mAP50) + **Semantic COCO Head Init** (`person→patient/doctor`, `bed→hospital_bed`, `chair/couch/bench→hospital_chair`) |
| **Nguồn ảnh thật train/val** | Trộn `hospital2` + `patient_doctor` + `doctor_v2` (thiếu nhãn scrubs) + `hospital_person` (nhầm mọi người là patient) | Chỉ `hospital2` + `patient_doctor` sạch; lọc `73` ảnh `.rf.` muối-tiêu/viền đen; sửa `95` polygon; khử trùng IoU ≥ 0.90 |
| **Tập kiểm tra ngoại vi** | Trộn `hospital_person` vào train/val; `giam_sat` chưa sửa polygon | Tách hoàn toàn `hospital_person` (`226` imgs) & `giam_sat` (`119` imgs) làm 2 lát cắt CCTV ngoại vi; giữ nguyên `Test_V1_Frozen` (`926` imgs) |
| **Domain Mask & Cân bằng** | 4-Tier (`pub_*` che toàn bộ lớp `2..16`, `pub_dv2_*` chỉ giữ `doctor`) | 2-Tier sạch (`sim_* → 0..16`, `pub_* → 0..1`) + `train_v3_balanced.txt` (`4x` patient-only, `3x` mixed, `1x` doctor-only) |
| **Lịch train & Early Stop** | 16–30 epoch không `trainer.stop`, lặp `epoch: 17`, `erasing=0.4` | Tối đa `100 epochs`, `eval_interval=1`, `patience=15` sau `warmup_min_epoch=15`, `trainer.stop=True` theo `Composite Val Score` (gồm cả `val_real_all17.op_f1`), tắt `erasing` & `randaugment` |
| **Checkpoint & Calibration** | `26.13 MB` chưa strip; không hiệu chỉnh ngưỡng thiết bị | `strip_optimizer()` (`~5.5 MB`) + hiệu chỉnh `equip_conf` trên `val` + Single-shot Guard (`--require-train-finished`) + `.onnx` parity |
| **Hạ tầng chạy** | Chỉ macOS MPS / CPU (`workers=0`) | Tự nhận CUDA `"0"` (Google Colab T4/L4/A100) / MPS / CPU + notebook Colab trọn gói |

---

## 2. Thống Kê Bộ Dữ Liệu `v3` (Đã Chạy & Kiểm Toán)

Lệnh tái lập:
```bash
python scripts/data_pipeline/build_merged_hospital_dataset.py --version v3
```

Kết quả từ `audit_merged_dataset()` (`data/hospital_merged_yolo26_v3/dataset_audit_report.json`):
- **`train`**: `4,129` ảnh (`3,715` Sim + `414` Public sạch) · `11,898` bboxes (`10,641` Sim + `1,257` Public). Danh sách train cân bằng [`configs/hospital_merged_v3_balanced_17class.yaml`](../../configs/hospital_merged_v3_balanced_17class.yaml) dùng `lists/train_v3_balanced.txt`.
- **`val`**: `694` ảnh (`655` Sim + `39` Public sạch) · `2,069` bboxes (`1,957` Sim + `112` Public).
- **`test` (`Test_V1_Frozen`)**: `926` ảnh (`884` Sim + `42` Public) · `3,209` bboxes (`3,082` Sim + `127` Public) — khóa SHA-256 bit-identical với Phase 1 & Phase 2 để so sánh công bằng với `yolo26n.pt` gốc (`5.63%` real 2-cls / `76.41%` real person unified) và `E4` (`72.92%` real 2-cls / `90.09%` sim 17-cls).
- **`test_hospital_person_cctv_external`**: `226` ảnh (`542` bboxes).
- **`test_giam_sat_cctv_external`**: `119` ảnh (`358` bboxes).
- **Làm sạch & Anti-leakage**: `73` bản `.rf.` nhiễu bị loại, `95` polygon chuyển sang tight bbox, `2` box trùng IoU ≥ 0.90 bị xóa, **`0` trùng SHA-256**, **`0` rò rỉ `dHash <= 8` xuyên split**, `Audit passed: True`.

---

## 3. Telemetry Toàn Diện & Bảo Vệ Chống Rò Rỉ Test

### 3.1 Thông số ghi tự động mỗi epoch (`training_telemetry.jsonl` & `.csv`)
- **Ultralytics Losses & LR**: `train/box_loss`, `train/cls_loss`, `train/dfl_loss`, `val/box_loss`, `val/cls_loss`, `lr/pg0..pg2`.
- **YOLO26 E2E Decomposed & Domain Loss (`InstrumentedDomainMaskedE2ELoss`)**: `o2m_box/cls/l1_loss`, `o2o_box/cls/l1_loss`, `domain_sim_imgs`, `domain_pub_imgs`, `domain_o2m/o2o_sim_bce`, `domain_o2m/o2o_pub_bce`.
- **Optimization & System**: pre-clip `grad_norm_mean/max/p95`, `grad_clip_count`, `weight_l2_norm`, `weight_delta_l2_norm`, `train_duration_s`, `val_duration_s`, `images_per_sec`, `process_max_rss_mb`, `gpu_mem_allocated_mb` / `mps_allocated_mb`.
- **Validation Multi-Slice & Early Stop**: `composite_score = 0.50 * (0.70 * val_real_2cls.mAP50_95 + 0.30 * val_real_all17.op_f1) + 0.50 * val_sim_17cls.mAP50_95`, `val_real_equip_fp` (báo nhầm lớp 2..16 trên ảnh thật không lọc), `val_sim_per_class_mAP50` (17 lớp), S/M/L recall, ECE, `epochs_since_best`.

### 3.2 Quy tắc Đánh giá Sau Huấn Luyện
1. Hiệu chỉnh ngưỡng thiết bị `equip_conf` **chỉ trên tập `val`** (`--calibrate-on-val`).
2. `eval_hospital_merged.py --split test --require-train-finished` từ chối chấm điểm nếu `val_selection_summary.json` chưa có `"train_finished": true` hoặc `Test_V1_Frozen` lệch checksum SHA-256.
3. Kết quả thực nghiệm sẽ được cập nhật vào tài liệu này và sinh tại `experiments/results/v3_coco_clean_test_640.json` sau khi hoàn tất lần chạy Colab GPU.

---

## 4. Bộ Trực Quan Hóa Hai Đối Tượng — 20 Biểu Đồ ([`generate_v3_report_and_viz.py`](../../scripts/eval/generate_v3_report_and_viz.py))

- **Nhóm A — Cho người không có context (`01..08`, hiển thị đầy đủ ngay trong Notebook):**
  - `01_story_what_changed_infographic.png`: Vì sao bản cũ (`E4` & `E5`) lỗi & 6 bản vá gốc của `v3.1` + so sánh headline.
  - `02_data_recipe_and_quarantine.png`: Công thức dữ liệu sạch vs phần bị cách ly & bảo chứng 0% leak.
  - `03_layperson_accuracy_scorecard.png`: Bảng điểm *"Trên 100 vật thể thật, AI bắt đúng bao nhiêu / sót / báo nhầm"*.
  - `04_training_journey_plain_story.png`: Câu chuyện hành trình học 2 giai đoạn (khóa nền COCO → mở khóa tinh chỉnh → đạt đỉnh → tự dừng đúng lúc).
  - `05_layperson_real_vs_sim_tradeoff.png`: Bản đồ "Không đánh đổi" (`Real ↔ Sim`) & đếm hộp TP/FN/FP qua từng thế hệ model.
  - `06..08_gallery_*_before_after.jpg`: Ảnh đối chứng trực quan qua nhiều thế hệ model (Real / CCTV / Sim).
- **Nhóm B — Phân tích Kỹ thuật Toàn Diện Từ Logs (`09..20`, hiển thị đầy đủ ngay trong Notebook) + HTML Dashboard:**
  - `09_train_loss_and_e2e_dynamics.png`: Box/Cls/L1 loss, **Val − Train Generalization Gap**, E2E `o2m`/`o2o`, Domain BCE Sim vs Real.
  - `10_optimization_backbone_protection.png`: Differential LR (Backbone vs Head), Pre-Clip Gradient L2 & Clip Rate, `ΔW`, **Backbone Drift khỏi COCO vs Val Person Unified**.
  - `11_val_trajectory_and_early_stop.png`: Quỹ đạo Val đa lát cắt, `Real Score` vs `Sim Score`, Equipment FP, Role Swaps & Early-Stop Patience.
  - `12_val_diagnostics_over_epochs.png`: Error Taxonomy, S/M/L Recall, ECE, Mean TP/FP Conf & Mean TP IoU xuyên suốt các epoch.
  - `13_sim_17cls_epoch_heatmap.png`: Heatmap hội tụ đủ 17 lớp Sim qua các epoch (đánh dấu Stage 1→2 & Best Epoch).
  - `14_test_milestone_comparison.png`: Benchmark Single-Shot Test công bằng (PR-curve full `conf>=0.001`, chú thích rõ zero-shot vs in-domain).
  - `15_test_sim_17cls_per_class_delta.png`: Xếp hạng đủ 17 lớp trên Sim Test + biểu đồ Delta xanh/đỏ so với `E4`.
  - `16_test_real_patient_doctor_deepdive.png`: Soi sâu `Patient`/`Doctor`/`Person Unified`, tác động `equip_conf` (raw vs calibrated) & 2 tập CCTV zero-shot.
  - `17_confusion_matrices_and_error_taxonomy.png`: Ma trận nhầm lẫn 18×18 có số % + phân loại 6 nhóm lỗi.
  - `18_pr_f1_iou_size_calibration.png`: PR Curves, Conf & Val-Calibration Sweep, IoU `0.50→0.95`, S/M/L Recall, ECE & TP/FP Histogram.
  - `19_worst_failure_images_audit.png`: Tỷ lệ ảnh 0 lỗi & Top-10 ảnh FN+FP nặng nhất (Real & Sim).
  - `20_system_latency_and_hardware.png`: Thời lượng/epoch, VRAM/RAM, Latency (`P50/P95/FPS`: GPU vs CPU vs ONNX) & **PyTorch ↔ ONNX Parity**.
  - Xuất báo cáo offline hoàn chỉnh: `experiments/results/hospital_merged_report_v3.html` và `experiments/results/hospital_merged_benchmark_v3.md`.

---

## 5. Post-Mortem Lần Chạy `E5_v3_coco_clean_100ep` & Các Bản Vá Cho `E6_v3_coco_protected_100ep` (`v3.1`)

Lần chạy `E5` trên Colab T4 đã bộc lộ **6 nguyên nhân** khiến điểm tổng thể thấp hơn `E4` (tất cả đã được vá triệt để trước lần chạy `E6`):
1. **Bug Evaluator (`eval_hospital_merged.py`):** Áp `--equip-conf 0.55` ngay trong `remap_predictions()` **trước `ap_per_class()`**, cắt cụt PR-curve của 15/17 lớp thiết bị (làm Sim Test tụt giả về `72.2%` dù Val Sim đạt `~95%` ngang `E4`). → **Đã sửa:** `ap_per_class()` luôn giữ đủ `conf >= 0.001`, `equip_conf` chỉ áp ở operating point + thêm guardrail `sim_recall_drop <= 2.5%` khi calibrate trên `val`.
2. **Bug AdamW `warmup_bias_lr = 0.1`:** Truyền `optimizer="AdamW"` bỏ qua nhánh `auto` của Ultralytics nên bias LR chạy tới `0.1` (gấp `100× lr0`) ở Ep 1–3 (`Max Grad L2 = 2,650`, `ΔWeight L2 = 125`). → **Đã sửa:** đặt cứng `warmup_bias_lr = 0.0`.
3. **Catastrophic Forgetting Backbone COCO:** `freeze=0`, `lr0=1e-3`, `cls=1.2` suốt 85 epoch trên 80% Sim 3D xóa mất khả năng nhìn người CCTV của COCO (`giam_sat` tụt `63.0% → 8.4%`, `real_person_unified` tụt `76.4% → 74.6%`). → **Đã sửa:** **2-Stage Backbone Protection** (`backbone_freeze_epochs=10` khóa `layers 0..10` + BN stats, sau đó mở khóa với **Differential LR `0.2×`**, `lr0=5e-4`, loss gain chuẩn `box=7.5, cls=0.5, dfl=1.5`) + theo dõi `backbone_drift_from_coco_l2` mỗi epoch.
4. **Overfit 414 ảnh Real:** Lặp cứng `4×/3×` suốt 85 epoch trong khi tắt sạch `erasing`/`mosaic` làm overfit nặng lớp `patient`. → **Đã sửa:** giảm lặp về `2×` patient / `1×` doctor, bật `erasing=0.25`, `scale=0.6`, `degrees=8.0`.
5. **Ảo giác thiết bị do copy COCO `bed`/`chair`:** Copy COCO `bed`/`chair` vào lớp bị mask `2..16` gây `24` FP thiết bị trên Val Real. → **Đã sửa:** `semantic_init` mặc định chỉ copy `COCO person → patient & doctor`.
6. **Composite Val Score & Số lượng biểu đồ:** Bổ sung `val_real_mAP50` + `val_real_person_unified` vào `Composite Val Score` (`warmup_min_epoch=20`, `patience=15`), nâng bộ trực quan hóa lên **20 biểu đồ** và hiển thị **đủ 20/20** ngay trong notebook Colab.

---

## 6. Trạng Thái Hiện Tại & Cách Chạy `E6` Trên Google Colab

- Mở [`notebooks/finetune_yolo26_v3_colab.ipynb`](../../notebooks/finetune_yolo26_v3_colab.ipynb), chọn `Select Kernel → Colab → GPU T4`, dán `HF_TOKEN` và bấm **Run All** (`RUN_NAME = "E6_v3_coco_protected_100ep"`). Toàn bộ checkpoint, telemetry, **20 biểu đồ** & HTML Dashboard sẽ tự đồng bộ về Hugging Face Hub + file `.zip`.
