# YOLO26n Hospital Sim+Real Merged v3 (Clean-From-COCO Pipeline)

`[STATUS: DRAFT]`

- **Motivation/Background**: Phân tích hậu kiểm đối với `v2` (`E4_v2_pub2x_4tier_lr8e4`) chỉ ra 15 lỗi cấu trúc từ dữ liệu (`hospital_person` đánh nhầm điều dưỡng/bác sĩ là `patient`, `doctor_v2` bỏ sót nhân viên mặc đồ xanh dương, ảnh `.rf.` nhiễu muối tiêu/viền đen, 95 polygon ở `giam_sat` bị cắt cụt) cho tới khởi tạo từ `v7-Boost` (mất nền tảng ngữ nghĩa COCO `person`/`bed`/`chair`) và dừng sớm sai tại Epoch 16 với checkpoint chưa strip optimizer.
- **Purpose**: Cung cấp cấu trúc đóng gói chuẩn hóa cho phiên bản `v3` (`yolo26n_hospital_merged_v3_best.pt` và `.onnx`), được huấn luyện sạch từ gốc COCO `yolo26n.pt` với `Semantic COCO Head Init`, `2-Tier Domain-Masked E2ELoss`, early stop trên tập `val`, hiệu chỉnh ngưỡng thiết bị `val`-only, và benchmark `test` một lần duy nhất.
- **Overview Pipeline**: Tải/dựng dataset `data/hospital_merged_yolo26_v3/` → khởi tạo ngữ nghĩa từ `models/yolo26n/yolo26n.pt` → huấn luyện tối đa 100 epoch (`patience=15`, `warmup_min_epoch=15`, `eval_interval=1`) → hiệu chỉnh `equip_conf` trên `val` → chấm single-shot trên `Test_V1_Frozen` + CCTV ngoại vi → xuất báo cáo 14 biểu đồ & HTML Dashboard.
- **Detailed Plan**:
  1. Dựng bộ dữ liệu `v3` sạch (`build_merged_hospital_dataset.py --version v3`).
  2. Huấn luyện trên Colab GPU (`notebooks/finetune_yolo26_v3_colab.ipynb` hoặc CLI `finetune_hospital_merged.py`).
  3. Chạy hiệu chỉnh ngưỡng `val` và xuất checkpoint `yolo26n_hospital_merged_v3_best.pt` + `.onnx` vào thư mục này.
  4. Chạy `eval_hospital_merged.py --require-train-finished --eval-v3-external` đúng một lần sau khi finetune kết thúc.
- **References**:
  - [EXP_02_YOLO26_V3_CLEAN_FROM_BASE.md](../../docs/experiments/EXP_02_YOLO26_V3_CLEAN_FROM_BASE.md)
  - [BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md](../../docs/bugs/BUG_03_YOLO26_V2_DATA_TRAINING_EVAL_DEFECTS.md)
  - [finetune_yolo26_v3_colab.ipynb](../../notebooks/finetune_yolo26_v3_colab.ipynb)
  - [finetune_hospital_merged.py](../../scripts/train/finetune_hospital_merged.py)
  - [eval_hospital_merged.py](../../scripts/eval/eval_hospital_merged.py)
- **Created**: 2026-12-13T18:35:00+07:00
- **Last Updated**: 2026-12-13T18:35:00+07:00

---

> [!NOTE]
> File trọng số nhị phân `.pt` và `.onnx` bị `.gitignore` (`/models/**/*.pt`, `/models/**/*.onnx`) giữ cục bộ và **không push lên Git**. Sau khi chạy xong notebook [finetune_yolo26_v3_colab.ipynb](../../notebooks/finetune_yolo26_v3_colab.ipynb) trên Google Colab (hoặc chạy CLI trên máy GPU), hãy chép các tệp sau vào thư mục này:
> - `models/yolo26n_hospital_merged_v3/yolo26n_hospital_merged_v3_best.pt` (~5.5 MB sau `strip_optimizer`)
> - `models/yolo26n_hospital_merged_v3/yolo26n_hospital_merged_v3_best.onnx`
> - `models/yolo26n_hospital_merged_v3/val_threshold_calibration.json` (tùy chọn, chứa ngưỡng `equip_conf` tối ưu đo trên `val`)

## 🚀 Lệnh Tái Lập Trọn Gói (Colab / GPU CLI)

```bash
# 1. Dựng bộ dữ liệu v3 (tự tải dataset công khai từ Hugging Face nếu chưa có)
python scripts/data_pipeline/build_merged_hospital_dataset.py --version v3

# 2. Finetune sạch từ gốc COCO yolo26n.pt (tối đa 100 epoch, val early stop)
python scripts/train/finetune_hospital_merged.py \
  --init-model models/yolo26n/yolo26n.pt \
  --semantic-coco-init \
  --data-yaml configs/hospital_merged_v3_balanced_17class.yaml \
  --merged-dir data/hospital_merged_yolo26_v3 \
  --run-name E5_v3_coco_clean_100ep \
  --epochs 100 \
  --batch 16 \
  --imgsz 640 \
  --lr0 1e-3 \
  --lrf 0.01 \
  --domain-masked-loss \
  --eval-interval 1 \
  --patience 15 \
  --warmup-min-epoch 15

# 3. Hiệu chỉnh ngưỡng thiết bị trên val (tuyệt đối không chạm tập test)
python scripts/eval/eval_hospital_merged.py \
  --model experiments/runs/E5_v3_coco_clean_100ep/weights/best_composite.pt \
  --merged-dir data/hospital_merged_yolo26_v3 \
  --calibrate-on-val \
  --output-json models/yolo26n_hospital_merged_v3/val_threshold_calibration.json

# 4. Chạy benchmark tập Test ĐÓNG BĂNG đúng 1 lần duy nhất sau khi train kết thúc
python scripts/eval/eval_hospital_merged.py \
  --model models/yolo26n_hospital_merged_v3/yolo26n_hospital_merged_v3_best.pt \
  --onnx-model models/yolo26n_hospital_merged_v3/yolo26n_hospital_merged_v3_best.onnx \
  --merged-dir data/hospital_merged_yolo26_v3 \
  --train-summary experiments/runs/E5_v3_coco_clean_100ep/val_selection_summary.json \
  --require-train-finished \
  --eval-v3-external \
  --output-json experiments/results/v3_coco_clean_test_640.json \
  --output-per-image-csv experiments/results/v3_per_image_errors.csv

# 5. Sinh 14 biểu đồ kỹ thuật + giải thích không cần ngữ cảnh + HTML Dashboard
python scripts/eval/generate_v3_report_and_viz.py \
  --run-dir experiments/runs/E5_v3_coco_clean_100ep \
  --test-json experiments/results/v3_coco_clean_test_640.json \
  --merged-dir data/hospital_merged_yolo26_v3 \
  --val-cal-json models/yolo26n_hospital_merged_v3/val_threshold_calibration.json \
  --new-ckpt models/yolo26n_hospital_merged_v3/yolo26n_hospital_merged_v3_best.pt
```

## 🧠 Sử dụng trong Runtime Robot (`sim_vision/python/detector.py`)

`sim_vision/python/detector.py` tự động ưu tiên tìm `models/yolo26n_hospital_merged_v3/yolo26n_hospital_merged_v3_best.pt` trước khi fallback sang `yolo26n_hospital_robot_v6_best`. Hỗ trợ truyền `equip_conf` riêng để giảm báo nhầm thiết bị trên camera thực:

```python
from sim_vision.python.detector import YoloDetector

detector = YoloDetector(conf=0.25, equip_conf=0.55)
```
