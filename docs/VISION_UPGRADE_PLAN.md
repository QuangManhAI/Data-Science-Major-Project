# VISION_UPGRADE_PLAN.md — Kế Hoạch Nâng Cấp & Tune Các Model Vision (Sim-to-Real)

- **Motivation/Background**: Hệ thống Robot trợ lý dẫn đường bệnh viện cần vận hành ổn định trong mô phỏng Godot và chuyển giao trực tiếp ra môi trường thực tế (Zero-Shot Sim-to-Real) mà hạn chế tối đa việc phải huấn luyện lại vision, đặc biệt ở bài toán phát hiện và định danh bệnh nhân ở mọi góc nhìn (kể cả khi quay lưng hoặc mặc đồng phục giống nhau).
- **Purpose**: Lập bảng kế hoạch tổng thể các model Vision mục tiêu (từ cốt lõi đến nâng cao), làm rõ mục đích từng model, phương án nâng cấp lên cấp độ mạnh nhất (SOTA), và lộ trình kiểm chứng Zero-Shot trên dữ liệu thực tế.
- **Overview Pipeline**: Rà soát kiến trúc vision hiện có trong `sim_vision/python/` và các báo cáo đánh giá thực nghiệm, sau đó đối chiếu với các kiến trúc SOTA tối ưu cho Sim-to-Real và real-time robotics.
- **Detailed Plan**: §1 Kiến trúc Vision mục tiêu; §2 Bảng danh mục Model Vision & Mục đích; §3 Phân tầng ưu tiên triển khai (Tier 1 vs. Tier 2); §4 Chiến lược Tune & Kiểm chứng Zero-Shot Sim-to-Real; §5 Câu hỏi chốt cấu hình trước khi triển khai.
- **References**: [sim_vision/python/detector.py](../sim_vision/python/detector.py), [sim_vision/python/yolo_server.py](../sim_vision/python/yolo_server.py), [sim_vision/python/identity/models.py](../sim_vision/python/identity/models.py), [sim_vision/python/identity/reid_service.py](../sim_vision/python/identity/reid_service.py), [sim_vision/reports/identity_eval.md](../sim_vision/reports/identity_eval.md), [sim_vision/reports/face_paste_eval.md](../sim_vision/reports/face_paste_eval.md), [agents/rules/MD_CONVENTION.md](../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-01T23:25:00+07:00
- **Last Updated**: 2026-12-10T18:05:00+07:00

---

`[STATUS: DRAFT]`

## Table of Contents

- [1. Kiến trúc Pipeline Vision mục tiêu](#1-kiến-trúc-pipeline-vision-mục-tiêu)
- [2. Bảng danh mục Model Vision & Mục đích](#2-bảng-danh-mục-model-vision--mục-đích)
- [3. Phân tầng ưu tiên triển khai](#3-phân-tầng-ưu-tiên-triển-khai)
- [4. Chiến lược Tune & Kiểm chứng Zero-Shot Sim-to-Real](#4-chiến-lược-tune--kiểm-chứng-zero-shot-sim-to-real)
- [5. Điểm cần thống nhất trước khi thực thi](#5-điểm-cần-thống-nhất-trước-khi-thực-thi)

---

## 1. Kiến trúc Pipeline Vision mục tiêu

Thay vì phụ thuộc vào một tín hiệu đơn lẻ (chỉ mặt hoặc chỉ Re-ID tĩnh từng frame), pipeline Vision cấp độ mạnh nhất kết hợp **Detection + Tracking (chống mất dấu khi robot xoay) + Hybrid Identity (Face cho cự ly gần/đồng phục + Full-Body Re-ID cho 360°/quay lưng)**:

```mermaid
flowchart LR
    CAM["Camera Robot<br/>(Godot Sim / Webcam Real)"] --> DET["1. Object & Person Detector<br/>(YOLO26s - Tuấn đã tune)"]
    DET --> TRK["2. Multi-Object Tracker<br/>(BoT-SORT + CMC)"]
    TRK -->|"Crop toàn thân"| REID["3. Full-Body Re-ID<br/>(OSNet-AIN / CLIP-ReID / TransReID)"]
    TRK -->|"Crop nửa trên (cự ly gần)"| FDET["4. Face Detector<br/>(SCRFD / RetinaFace)"]
    FDET -->|"5-point aligned"| FREC["5. Face Recognition<br/>(AdaFace / ArcFace)"]
    TRK -.->|"Tùy chọn HRI"| POSE["6. Pose & Orientation<br/>(YOLO11-Pose / RTMPose)"]
    CAM -.->|"Tùy chọn Real RGB"| DEPTH["7. Monocular Depth<br/>(Depth Anything V2)"]
    REID --> FUSE["Identity Fusion &<br/>Multi-View Gallery"]
    FREC --> FUSE
    FUSE --> OUT["Target Patient Lock<br/>(ID, Box, Distance, Confidence)"]
```

---

## 2. Bảng danh mục Model Vision & Mục đích

| STT | Nhiệm vụ (Task) | Model hiện tại trong Repo | Model đề xuất nâng cấp (Cấp độ mạnh nhất) | Mục đích & Giá trị cốt lõi trong hệ thống | Mức độ Sim-to-Real (Zero-Shot) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Object & Person Detection** | `yolo26n_hospital_robot_best_map92.6.pt` (17 lớp sim) / `yolov8n.pt` ([detector.py](../sim_vision/python/detector.py)) | **YOLO26s (Tuấn đã tune)** + tùy chọn **YOLO26s / YOLOv8 pretrained COCO** (chế độ Zero-Shot Real cho lớp `person`) | Phát hiện bệnh nhân, bác sĩ và 15 loại vật cản bệnh viện; dùng thẳng weight `YOLO26s` Tuấn đã tune (không train lại từ đầu), chỉ kiểm chứng thêm độ nhạy lớp `person` trên ảnh thật. | **Trung bình–Cao** (phụ thuộc tập train của Tuấn có mix ảnh thật hay không; có fallback COCO `person` cho demo thật). |
| **2** | **Multi-Object Tracking (MOT)** | Chưa có tracker chuyên dụng (so khớp trực tiếp theo frame) | **BoT-SORT** (Kalman + Camera Motion Compensation + Appearance) hoặc **ByteTrack** | Giữ ổn định `track_id` khi robot quay đầu/di chuyển, khi bệnh nhân bị che khuất tạm thời hoặc có người đi cắt ngang; giảm nhiễu box và tiết kiệm gọi Re-ID. | **Rất cao** (thuật toán hình học + motion, không phụ thuộc domain ảnh). |
| **3** | **Full-Body Person Re-ID** | `OSNet x0.25` MSMT17 ([models.py](../sim_vision/python/identity/models.py)) | **OSNet-AIN x1.0** (chuyên Domain Generalization) hoặc **CLIP-ReID / TransReID (ViT-Base)** | Định danh bệnh nhân **360° (trước / ngang / quay lưng)** ở khoảng cách **1–6 m** khi dẫn đường — giải quyết triệt để điểm chết của nhận diện mặt. | **Rất cao** (pretrained trên tập người thật lớn MSMT17 / CLIP; OSNet-AIN chống lệch màu/ánh sáng tốt nhất). |
| **4** | **Face Detection** | `YuNet` (`face_detection_yunet_2023mar.onnx`) | **SCRFD-10GF** (InsightFace) hoặc **RetinaFace (ResNet50)** | Phát hiện khuôn mặt và 5 điểm mốc (landmarks) cực nhạy ở lúc `enroll` (nói chuyện), chịu được góc nghiêng đầu, ngược sáng, đeo khẩu trang bệnh viện và khoảng cách xa hơn YuNet. | **Rất cao** (pretrained trên WIDER FACE ảnh thật). |
| **5** | **Face Recognition** | `SFace` (chỉ dùng đo thử nghiệm trong [eval_faces.py](../sim_vision/python/identity/eval_faces.py)) | **AdaFace (IR-50 / IR-101, WebFace12M)** hoặc **ArcFace (Glint360K / `buffalo_l`)** | Xác thực danh tính độ tin cậy cực cao khi bệnh nhân quay mặt nhìn robot; **giải cứu trường hợp 2 bệnh nhân mặc đồng phục bệnh viện giống hệt nhau** (khi Re-ID quần áo dễ nhầm). AdaFace tối ưu riêng cho ảnh mờ/nhỏ của camera robot. | **Rất cao** (pretrained trên hàng chục triệu ảnh mặt người thật). |
| **6** | **Identity Fusion & Gallery** *(Logic/Algorithm)* | So khớp 1–2 vector cosine tĩnh | **Multi-View Gallery + EMA Update + Dual-Threshold Gate** (kết hợp điểm Face + Re-ID + Track IoU) | Tự động lưu mẫu nhiều góc (trước + ngang + lưng) khi đang khóa chắc đối tượng; tránh trôi đặc trưng (drift) sang người lạ nhờ ngưỡng an toàn kép. | **100%** (thuần toán học, dùng chung y hệt giữa Sim và Real). |
| **7** | **Human Pose & Orientation** *(Tùy chọn HRI)* | Chưa có | **YOLO11-Pose (s/m)** hoặc **RTMPose-m** | Nhận biết hướng vai/đầu bệnh nhân (đang nhìn robot hay quay lưng), hành động vẫy tay gọi trợ giúp, hoặc ngã; điều phối thông minh khi nào kích hoạt Face vs. Re-ID. | **Rất cao** (pretrained COCO Keypoints). |
| **8** | **Monocular Depth Estimation** *(Tùy chọn Real RGB)* | Dùng tọa độ/box trong Godot | **Depth Anything V2 (Small / Base)** | Ước lượng khoảng cách mét (relative/metric depth) tới bệnh nhân và vật cản chỉ từ 1 camera RGB thường khi mang ra chạy ngoài đời thật (không cần LiDAR). | **Rất cao** (zero-shot foundation model trên ảnh thật). |

---

## 3. Phân tầng ưu tiên triển khai

Để đạt sức mạnh tối đa mà vẫn giữ tốc độ real-time (**≥ 20–30 FPS**) và bám sát mục tiêu **Zero-Shot Real-World**:

- **Tier 1 — Cốt lõi (Làm trước, tác động trực tiếp nhất đến định danh & Sim-to-Real):**
  1. **Full-Body Re-ID:** Nâng từ `OSNet x0.25` lên **OSNet-AIN x1.0** và/hoặc **CLIP-ReID / TransReID** (so sánh A/B trực tiếp trên cùng bộ test).
  2. **Face Detection + Recognition:** Nâng từ `YuNet + SFace` lên **SCRFD-10GF + AdaFace / ArcFace** để hỗ trợ `enroll` và tái xác nhận khi mặc đồng phục giống nhau.
  3. **Tracking + Identity Fusion:** Tích hợp **BoT-SORT** + **Multi-View Gallery + Fusion (Face + Re-ID)**.
  4. **Detector:** Tích hợp weight **`YOLO26s` Tuấn đã tune** vào [detector.py](../sim_vision/python/detector.py) (thay thế `yolo26n`), đồng thời test nhanh xem `YOLO26s` đó detect người ngoài đời thật tốt không — nếu bị hụt do domain sim thì bật chế độ fallback `person` COCO khi demo Zero-Shot Real.

- **Tier 2 — Nâng cao (Bổ sung nếu dư ngân sách tính toán & thời gian):**
  5. **Pose (`YOLO11-Pose`):** Bắt cử chỉ gọi robot & góc xoay thân.
  6. **Depth (`Depth Anything V2 Small`):** Đo khoảng cách ngoài đời thật từ webcam thường.

---

## 4. Chiến lược Tune & Kiểm chứng Zero-Shot Sim-to-Real

Nguyên tắc xuyên suốt: **Không train model định danh trên ảnh sim Godot** — toàn bộ model định danh (Re-ID, Face) dùng trọng số pretrained từ người thật và chỉ **tune siêu tham số vận hành** (ngưỡng cosine, kích thước gallery, tốc độ EMA, trọng số fusion, cấu hình tracker, TTA/flip embedding, độ phân giải crop).

1. **Tối ưu Inference (Tốc độ & Chất lượng):**
   - Xuất ONNX / FP16 (chạy trên Apple Silicon MPS hoặc NVIDIA CUDA TensorRT/ONNXRuntime).
   - Dùng **Horizontal Flip TTA** cho Re-ID embedding lúc `enroll` (lấy trung bình vector ảnh gốc + ảnh lật ngang để tăng độ bền góc nhìn mà không tốn FPS lúc `track`).
   - Chỉ chạy **Face Detector + Face Recognition** khi bệnh nhân ở cự ly gần (chiều cao box > 25% khung hình) hoặc khi `enroll` / nghi ngờ trùng đồng phục.
2. **Bộ Benchmark đối chứng 2 chiều (Sim vs. Real — cùng 1 trọng số):**
   - **Trên Sim (Godot):** Đo lại trên cùng tập ảnh của [identity_eval.md](../sim_vision/reports/identity_eval.md) và [face_paste_eval.md](../sim_vision/reports/face_paste_eval.md) để so trực tiếp độ cải thiện (Rank-1, TAR@FAR=1%, quay lưng 1–3 m, trùng đồng phục).
   - **Trên Real (Zero-Shot):**
     - `data/faces_vn/` *(thư mục benchmark dự kiến — chưa có sẵn trên repo/đĩa hiện tại, cần thu thập hoặc mount khi chạy test thực tế)*: Đo độ nhạy & độ chính xác **SCRFD + AdaFace/ArcFace** trên ảnh mặt người Việt thật.
     - **Webcam / Video thực tế (tự quay hành lang):** Test trực tiếp toàn pipeline `YOLO + BoT-SORT + OSNet-AIN/TransReID + SCRFD + AdaFace` trên người thật đi lại (quay mặt, quay lưng, có người cắt ngang) mà **không train lại bất kỳ lớp trọng số nào**.

---

## 5. Điểm cần thống nhất trước khi thực thi

1. **Phần cứng chạy chính lúc demo & benchmark:** Mac Apple Silicon (`MPS`) hay máy Windows có NVIDIA GPU (`CUDA`)? *(Quyết định chọn `OSNet-AIN x1.0` vs. `TransReID/CLIP-ReID`, và chạy `YOLO26s` mặc định hay mở rộng đối chứng thêm `YOLO11m` / `RT-DETR-L` trên ảnh thật để giữ ≥ 20–30 FPS).*
2. **Phạm vi triển khai đợt này:** Chốt làm trọn bộ **Tier 1 (STT 1–6)** trước, hay có muốn đưa thêm **Pose (STT 7)** / **Depth (STT 8)** vào ngay?
3. **Nguồn dữ liệu Real-World để benchmark Re-ID:** Tự quay 2–3 clip điện thoại ngoài hành lang, hay tải thêm 1 tập test chuẩn công khai (như Market-1501 / VIPeR) để có thêm chỉ số chuẩn học thuật?
