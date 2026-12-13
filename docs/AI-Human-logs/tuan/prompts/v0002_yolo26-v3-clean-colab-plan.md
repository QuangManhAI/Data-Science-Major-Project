# Prompt Log v0002 — Thống Nhất Dữ Liệu v3, Làm Lại Từ YOLO26 Gốc, Telemetry Toàn Diện & Chuyển Colab

- **Motivation/Background**: Người dùng xác nhận mô hình `v2` (`E4`) bị hỏng qua đánh giá thực tế và yêu cầu rà soát toàn bộ lỗi từ gốc, thống nhất lại bộ dữ liệu sạch, huấn luyện lại từ YOLO26n gốc (`100` epoch, early stop trên `val`, benchmark `test` đúng 1 lần sau khi train xong), log mọi thông số train/val/test, trực quan hóa cả chuyên sâu lẫn không cần context, đồng thời chuẩn bị đẩy hết lên Git để chạy trên Google Colab.
- **Purpose**: Ghi nhận lại chuỗi yêu cầu `/plan` + `/grill-me`, các quyết định thiết kế đã thống nhất, kiểm chứng kỹ thuật và bàn giao môi trường chạy trên Colab GPU.
- **Overview Pipeline**: Kiểm toán toàn diện `E4` & dataset (`15` lỗi) → phỏng vấn chốt phương án (`/grill-me` Q1–Q5) → lập kế hoạch & cài đặt đầy đủ `v3` dataset/semantic-init/trainer/eval/viz/detector/Colab notebook → chạy kiểm tra `pytest` & audit `v3` → push Git.
- **Detailed Plan**: §1 Tóm tắt Chuỗi Prompt; §2 Chốt Quyết Định Kỹ Thuật (`Q1–Q5`); §3 Artifacts Đã Tạo/Cập Nhật; §4 Kết Quả Kiểm Chứng Cục Bộ Trước Khi Push Git.
- **References**: [`EXP_02_YOLO26_V3_CLEAN_FROM_BASE.md`](../../../experiments/EXP_02_YOLO26_V3_CLEAN_FROM_BASE.md), [`BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md`](../../../bugs/BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md), [`Tuan.md`](../../Tuan.md) (`D-080..D-083`).
- **Created**: 2026-12-13T18:40:00+07:00
- **Last Updated**: 2026-12-13T18:40:00+07:00

---

## 1. Chuỗi Prompt Của Người Dùng

1. `/plan` Yêu cầu kiểm toán vì sao kết quả finetune `v2` (`E4`) bị hỏng, liệt kê toàn bộ bugs dữ liệu/mô hình/codebase, thống nhất bộ dữ liệu sạch, kiểm tra hướng train thẳng từ YOLO26n gốc (`100 epochs`, early stop bằng `val`, benchmark `test` đúng 1 lần sau train), log tất cả thông số có thể và vẽ biểu đồ cho cả người đọc kỹ thuật lẫn người không có ngữ cảnh.
2. `/grill-me` Chốt từng quyết định thiết kế cụ thể (`v3` data filtering, chọn base model COCO `yolo26n.pt` + Semantic Head Init thay cho `v7-Boost`, 2-Tier loss & kiểm soát ảo giác thiết bị, thông số early stop `patience=15`, đóng gói & runtime fallback).
3. `/plan` Rà soát kỹ lại xem hướng đi (`model`, `data`, `Colab portability`) đã chuẩn xác chưa.
4. `/plan` Yêu cầu kiểm tra toàn bộ thay đổi, hoàn thiện notebook/tài liệu/kiểm thử và push hết lên Git (bao gồm plan & giải pháp) để chuyển sang chạy trên Google Colab.

## 2. Các Quyết Định Đã Chốt (`D-080` → `D-083`)

- **Dữ liệu (`D-080`)**: Xây `data/hospital_merged_yolo26_v3/` dùng duy nhất nguồn 2-lớp sạch (`hospital2` + `patient_doctor`), loại bỏ `doctor_v2`, `hospital_person` và `giam_sat` khỏi train/val (cách ly 2 bộ cuối thành lát cắt CCTV ngoại vi), lọc `73` ảnh `.rf.` nhiễu muối-tiêu/viền đen, sửa `95` polygon, giữ nguyên `Test_V1_Frozen`, tạo `train_v3_balanced.txt`.
- **Model gốc & Semantic Head Init (`D-081`)**: Train 1 lần duy nhất thẳng từ `models/yolo26n/yolo26n.pt` (COCO) với `apply_semantic_coco_head_init()` (`person → patient/doctor`, `bed → hospital_bed`, `chair/couch/bench → hospital_chair`) trên cả `cv3` và `one2one_cv3`.
- **Huấn luyện, Early Stop & Đánh giá Trung thực (`D-082`)**: Chạy tối đa `100` epoch, `eval_interval=1`, `patience=15`, `warmup_min_epoch=15`, `trainer.stop=True` theo `Composite Val Score` có phạt FP thiết bị 17 lớp trên `val_real`, tắt `erasing` & `randaugment`, hiệu chỉnh `equip_conf` trên `val`, bảo vệ single-shot `test` qua `--require-train-finished`, hỗ trợ GPU CUDA Colab (`device="0"`, `workers>0`).
- **Đóng gói, Trực quan hóa & Bàn giao Colab (`D-083`)**: Sinh `14` biểu đồ + HTML Dashboard (`generate_v3_report_and_viz.py`), cập nhật `detector.py` ưu tiên `v3` fallback về `v6_best`, cung cấp `notebooks/finetune_yolo26_v3_colab.ipynb` tuân thủ `NOTEBOOK_HEADER_CONVENTION.md` (không vòng lặp train nội tuyến).

## 3. Kiểm Chứng Trước Khi Push Git

- `build_merged_hospital_dataset.py --skip-download --version v3`: `Audit passed: True` (`train=4129`, `val=694`, `test=926`, `ext_hp=226`, `ext_gs=119`, `0` SHA-256/dHash leak).
- `pytest sim_vision/python/tests/test_detector.py -v`: `6 passed`.
- `pytest tests/test_merged_pipeline.py tests/test_camera_vision_model.py -v`: `20 passed` (bao gồm verify `HospitalMergedTrainer.setup_model()` với `yolo26n.pt` thật & `configs/hospital_merged_v3_balanced_17class.yaml`).
