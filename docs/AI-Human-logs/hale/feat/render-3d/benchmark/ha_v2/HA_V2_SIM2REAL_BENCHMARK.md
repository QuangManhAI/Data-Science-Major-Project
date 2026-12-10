# Sim-to-Real AI Benchmark — Digital Twin Hà (`ha_v2`)

- **Ngày chạy:** 2026-12-10
- **Đối tượng:** `ha_v2` (Hà mặc áo polo trắng cổ/viền xanh ngọc + quần dài đen sọc xanh, chiều cao đo `1.79 m`, rig `human_m06`)
- **Bộ dữ liệu Real:** `notworLe/thu-video-3d/ha/ha_3a` — **60 ảnh thật** (`5` khoảng cách `1.0–5.0 m` × `6` góc `0°, +45°, -45°, +90°, -90°, 180°` × `2` ảnh/góc)
- **Bộ dữ liệu Sim:** `capture_benchmark_ha_v2.gd` — **330 frame Godot** (`ha_v2` + 10 NPC đối chứng, `1.0–5.0 m` × `6` góc, `640×480`, FOV `70°`, `SS=2`)
- **Stack AI Vision:** `yolo26n_hospital_robot_best_map92.6.pt`, `yolov8n.pt` (COCO đối chứng), `YuNet` + `SFace` (`128-D`, ngưỡng `0.363`), `OSNet x0.25 MSMT17` (`512-D`)

---

## 1. Bảng kết quả tổng hợp (`ha_v2`, 11-way gallery)

| Hạng mục | Metric | Kết quả | Ghi chú |
|---|---|---:|---|
| **YOLO Detection** | `YOLO Robot v6` (Sim `1–5m`) | **`100.0%`** | 30/30 frame Sim |
| | `YOLOv8n COCO` (Real / Sim `1–5m`) | **`100.0% / 100.0%`** | `conf = 0.81–0.94` |
| | `YOLO Robot v6` (Real `ha_3a` ngoài trời) | `3.3%` | Overfit bối cảnh phòng bệnh viện |
| **Face (YuNet + SFace)** | `YuNet` phát hiện mặt (Sim `1–5m`) | **`100.0%`** | Đủ mọi góc trước |
| | `SFace Sim → Real enroll` (`1m / 2m / 3m`) | **`0.56 / 0.49 / 0.44`** | Vượt xa ngưỡng `0.363` |
| | **Face 11-way Rank-1 `Sim → Real` (`1–3m` & `1–5m`)** | **`100.0%`** | Không nhận nhầm |
| | **Face 11-way Rank-1 `Real → Sim` (`1–3m`)** | **`87.5%`** | `1–5m`: `50.0%` |
| | **FAR người lạ (Mặt)** | **`0.0%`** | Ngưỡng `0.363` |
| **Body Re-ID (OSNet)** | **OSNet Paired Cos (`Sim ↔ Real`, `1–5m`)** | **`0.6932`** (oracle **`0.7301`**) | Trần `Real↔Real = 0.9765`, gap trung vị `+0.2135` |
| | **Body 11-way Rank-1 `Sim → Real` (`1–5m`)** | **`100.0%`** | `Own 0.741` vs `Stranger 0.493` |
| | **Body 11-way Rank-1 `Real → Sim` (`1–5m`)** | **`89.7%`** | `Own 0.701` vs `Stranger 0.628` |
| | **Back `180°` Rank-1 `Sim → Real` (`1f / 2f`)** | **`100.0% / 100.0%`** | Nhận đúng cả khi quay lưng |
| | **FAR người lạ (Thân)** | **`0.33%`** | Ngưỡng `FAR 1%`: `0.611` (Real) / `0.639` (Sim) |

---

## 2. Biểu đồ & Bằng chứng trực quan

- **Heatmaps 5 khoảng cách × 6 góc (YOLO / SFace / OSNet):** [`artifacts/ha_v2_sim2real_heatmaps.png`](./artifacts/ha_v2_sim2real_heatmaps.png)
- **Đường cong Sim–Real Gap theo khoảng cách (`1m–5m`):** [`artifacts/ha_v2_gap_curves_by_distance.png`](./artifacts/ha_v2_gap_curves_by_distance.png)
- **Chẩn đoán YOLO Robot vs YOLO COCO:** [`artifacts/ha_v2_yolo_vs_coco_diagnosis.png`](./artifacts/ha_v2_yolo_vs_coco_diagnosis.png)
- **Lưới so sánh Real vs Sim 2m:** [`artifacts/ha_v2_real_vs_sim_grid_2m.png`](./artifacts/ha_v2_real_vs_sim_grid_2m.png)
- **Số liệu thô:** [`metrics.json`](./metrics.json) · [`per_frame_results.csv`](./per_frame_results.csv)
