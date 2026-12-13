# 🤖 YOLO26n Hospital Sim+Real Merged v2 (Phase 2 Champion)

- **Motivation/Background**: Đóng gói checkpoint tốt nhất (`E4_v2_pub2x_4tier_lr8e4`, Epoch 16) khắc phục triệt để sụp đổ Sim-to-Real của các model thuần mô phỏng (`v6`/`v7-Boost`) mà vẫn giữ nguyên 15 lớp thiết bị y tế.
- **Purpose**: Cung cấp Model Card chuẩn hóa và metadata tái lập cho phiên bản `yolo26n_hospital_merged_v2_best.pt` (`2.39M` params, `6.64 ms / 128.7 FPS` @ `imgsz=640` trên Apple M4 MPS).
- **Overview Pipeline**: Finetune từ `v7-Boost` trên bộ hợp nhất sạch `data/hospital_merged_yolo26_v2/` (`4,397` train, `750` val) bằng `4-Tier Domain-Masked E2ELoss`, chọn checkpoint duy nhất qua `Composite Val Score v2` và chấm single-shot trên `Test_V1_Frozen` + `test_patient_cctv`.
- **Detailed Plan**: Thông số tổng quan; Bảng nghiệm thu trên Frozen Test; Tệp tin trong thư mục; Hướng dẫn chạy suy luận & tải/tái tạo weights.
- **References**: [EXP_01_YOLO26_SIM_REAL_MERGED.md](../../docs/experiments/EXP_01_YOLO26_SIM_REAL_MERGED.md), [hospital_merged_benchmark.md](../../experiments/results/hospital_merged_benchmark.md), [finetune_hospital_merged.py](../../scripts/train/finetune_hospital_merged.py).
- **Created**: 2026-12-13T16:35:00+07:00
- **Last Updated**: 2026-12-13T16:35:00+07:00

---

## 📊 Kết Quả Nghiệm Thu (`imgsz=640`, 0% Data Leakage)

| Lát cắt Test Đóng Băng | mAP@50 | mAP@50-95 | F1 @ conf=0.25 | So với `v7-Boost` gốc |
|---|---:|---:|---:|---:|
| **Real Public 2-Class (`patient`/`doctor`, 42 imgs)** | **72.92%** | **36.02%** | **73.47%** | **+58.92 điểm** (`14.00% → 72.92%`) |
| **Real Person Unified (`person`, 42 imgs)** | **84.72%** | **43.52%** | **78.37%** | Vượt `Pretrained COCO` (`76.41%`) |
| **CCTV Bệnh Nhân Việt Nam (`test_patient_cctv`, 27 imgs)** | **90.43%** | **58.03%** | **90.00%** | **+84.76 điểm** (`5.67% → 90.43%`) |
| **Sim Hospital Đủ 17 Lớp (884 imgs, `custom` / `official`)** | **90.09%** / **89.54%** | **66.29%** / **64.58%** | **90.26%** | Không quên thiết bị (`+0.78 mAP50-95`) |

- **Per-Class Real 2-Class:** `patient = 60.76% mAP@50` · `doctor = 85.08% mAP@50`.
- **Tốc độ suy luận (Apple M4 MPS):** `P50 = 6.64 ms`, `P95 = 7.83 ms`, **`128.7 FPS`**.

---

## 📂 Tệp Tin & Hướng Dẫn Tái Tạo Weights

> [!NOTE]
> File nhị phân `.pt` bị `.gitignore` (`/models/**/*.pt`) giữ cục bộ và **không push lên Git**. Để tái lập checkpoint từ đầu trên máy khác:
> 1. `python scripts/data_pipeline/build_merged_hospital_dataset.py --version v1`
> 2. `python scripts/data_pipeline/build_merged_hospital_dataset.py --skip-download --version v2`
> 3. `python scripts/train/finetune_hospital_merged.py --init-model models/yolo26n_hospital_robot_v7_boost/yolo26n_hospital_robot_v7_boost_best.pt --data-yaml configs/hospital_merged_v2_pub2x_17class.yaml --run-name E4_v2_pub2x_4tier_lr8e4 --epochs 16 --batch 16 --imgsz 640 --lr0 8e-4 --domain-masked-loss --eval-interval 2 --merged-dir data/hospital_merged_yolo26_v2`

```python
from ultralytics import YOLO

model = YOLO("models/yolo26n_hospital_merged_v2/yolo26n_hospital_merged_v2_best.pt")
results = model.predict(source="camera_frame.jpg", imgsz=640, conf=0.25)
```
