# 🤖 YOLO26n Hospital Robot Perception Model (Production Release)

- **Tên mô hình chính thức (Best Model)**: `yolo26n_hospital_robot_v7_boost_best`
- **Phiên bản cao nhất**: **v7-Boost** (Golden Architecture Boosted)
- **Kiến trúc**: YOLO26n Nano (2.39M parameters, 5.4 GFLOPs @ 640 / 8.5 GFLOPs @ 800)
- **Bộ dữ liệu huấn luyện**: 5,254 frames chuẩn vàng (3,715 Train, 655 Val, 884 Test Benchmark)
- **Kiểm toán bảo mật**: 100% Zero Data Leakage (SHA-256)

---

## 📊 So Sánh & Nghiệm Thu Hiệu Năng Thực Tế

| Phiên bản | Train Run | Validation mAP@50 | Validation mAP@50-95 | Trạng thái |
|---|---|:---:|:---:|---|
| **v7-Boost (Best)** 🏆 | `yolo26n_golden_17class_v7_boost` | **96.08%** | **73.05%** | **Mô hình đỉnh cao nhất** |
| **v6 (Golden)** | `yolo26n_golden_17class_v6` | 95.12% | 70.55% | Bản kiến trúc tiền nhiệm |
| **Micro (Ultra-light)** | `yolo26_micro_golden_17class` | 90.44% | 57.91% | Bản nén siêu nhẹ (0.62M params) |

---

## 📂 Danh Sách Tệp Mô Hình Trong Thư Mục Này
1. `yolo26n_hospital_robot_v7_boost_best.pt`: Tệp trọng số gốc PyTorch cao nhất toàn dự án (**v7-Boost**, mAP@50 96.08%, 5.3 MB).
2. `yolo26n_hospital_robot_v7_boost_best.onnx`: Tệp ONNX chuẩn 800px đa nền tảng cho C++, Python, Godot, ROS2, TensorRT (9.9 MB).
3. `yolo26n_hospital_robot_best_map92.6.pt` & `.onnx`: Bản phát hành v6 tiền nhiệm.
4. `classes_17.json` & `classes.txt`: Danh sách 17 nhãn ID và Class Name.
5. `data.yaml`: File cấu hình YOLO chuẩn.

---

## 🏷️ Danh Sách 17 Lớp Đối Tượng
```json
{
  "0": "patient",
  "1": "doctor",
  "2": "wheelchair",
  "3": "queue_kiosk",
  "4": "reception_counter",
  "5": "sanitizer_stand",
  "6": "pccc_station",
  "7": "medical_waste_bin",
  "8": "water_dispenser",
  "9": "wc_station",
  "10": "elevator_doors",
  "11": "hospital_bed",
  "12": "stretcher_cart",
  "13": "iv_stand",
  "14": "medical_trolley",
  "15": "vital_monitor",
  "16": "hospital_chair"
}
```

---

## 🚀 Hướng Dẫn Sử Dụng Nhanh (Python)
```python
from ultralytics import YOLO

# 1. Nạp mô hình PyTorch v7-Boost tốt nhất
model = YOLO("model/yolo26n_hospital_robot_v7_boost_best.pt")

# 2. Hoặc nạp mô hình ONNX
# model = YOLO("model/yolo26n_hospital_robot_v7_boost_best.onnx")

# 3. Dự đoán trên ảnh camera robot
results = model.predict(source="camera_frame.jpg", imgsz=800, conf=0.25)
for r in results:
    r.show()
```
