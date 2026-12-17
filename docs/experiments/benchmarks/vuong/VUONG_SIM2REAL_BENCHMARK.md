# Benchmark Sim-to-Real — Digital Twin `Vuong` (`m06 + ScanHead skinned`, bản canonical trong Godot)

- **Motivation/Background**: Xác thực chất lượng ghép đầu quét 3D thật của `Vuong` lên thân rigged `Male_Adult_06` (skinned lên chung `Skeleton3D`), khả năng nhận diện Sim↔Real và mức độ tương thích khi tích hợp làm bệnh nhân chính (`$Human`) trong môi trường bệnh viện Godot.
- **Purpose**: Tổng hợp kết quả benchmark giữa ảnh người thật (`vuong_3a`) và mô phỏng Godot (canonical `m06 + ScanHead skinned`), kèm kiểm tra khớp cổ skinned, benchmark ReID/detection trên 1232 frame và ghi chú các mục chờ số liệu production.
- **Overview Pipeline**: NPC được dựng runtime bằng `VuongNpc.build()` / `VuongNpc.apply_to()` (thân `Male_Adult_06` + `vuong_head` skinned với weights `Bip01 Head → Neck → Spine2`); capture identity bằng `capture_identity.gd` (1232 frame, 11 identities × 2 poses × 7 distances × 8 views); chấm bằng `identity/eval_capture.py` (YOLO + YuNet + OSNet x0.25).
- **Detailed Plan**: §1 Cấu hình Thí nghiệm & Tích hợp Godot; §2 Tóm tắt Kết quả Chính; §3 Đánh giá Hình học, Khớp cổ & Skinning; §4 Benchmark AI Sim↔Real theo Khoảng cách & Góc nhìn; §5 Phân tích Lỗi & Khuyến nghị; §6 Danh mục Biểu đồ, Dữ liệu & Bằng chứng.
- **References**: [vuong_npc.gd](https://github.com/QuangManhAI/Data-Science-Major-Project/blob/rl-v3-engage/sim_vision/godot/tools/vuong_npc.gd), [scan_head_vuong.gd](https://github.com/QuangManhAI/Data-Science-Major-Project/blob/rl-v3-engage/sim_vision/godot/tools/scan_head_vuong.gd), [capture_identity.gd](../../../../sim_vision/godot/tools/capture_identity.gd), [eval_capture.py](../../../../sim_vision/python/identity/eval_capture.py), [UYEN_RECONSTRUCTION_PHASE7_FINAL_RENDERING.md](https://github.com/QuangManhAI/Data-Science-Major-Project/blob/rl-v3-engage/reports/ariadne/UYEN_RECONSTRUCTION_PHASE7_FINAL_RENDERING.md).
- **Created**: 2026-12-10T23:05:00+07:00
- **Last Updated**: 2026-12-10T23:05:00+07:00

[STATUS: COMPLETED — với 1 mục PENDING số liệu production (§4.3)]

---

## Mục lục

- [1. Cấu hình Thí nghiệm & Tích hợp Godot](#1-cấu-hình-thí-nghiệm--tích-hợp-godot)
- [2. Tóm tắt Kết quả Chính](#2-tóm-tắt-kết-quả-chính)
- [3. Đánh giá Hình học, Khớp cổ & Skinning](#3-đánh-giá-hình-học-khớp-cổ--skinning)
- [4. Benchmark AI Sim↔Real](#4-benchmark-ai-simreal)
  - [4.1. Detection & Face theo Khoảng cách](#41-detection--face-theo-khoảng-cách)
  - [4.2. ReID Rank-1 theo Khoảng cách, Góc nhìn & từng Identity](#42-reid-rank-1-theo-khoảng-cách-góc-nhìn--từng-identity)
  - [4.3. PENDING — Weights YOLO production](#43-pending--weights-yolo-production)
- [5. Phân tích Lỗi (Error Analysis) & Khuyến nghị](#5-phân-tích-lỗi-error-analysis--khuyến-nghị)
- [6. Danh mục Biểu đồ, Dữ liệu & Bằng chứng](#6-danh-mục-biểu-đồ-dữ-liệu--bằng-chứng)

---

## 1. Cấu hình Thí nghiệm & Tích hợp Godot

- **Tích hợp trong Godot (bản canonical: `m06 + ScanHead skinned`)**:
  - Build NPC: [vuong_npc.gd](https://github.com/QuangManhAI/Data-Science-Major-Project/blob/rl-v3-engage/sim_vision/godot/tools/vuong_npc.gd) — `VuongNpc.build(scanbody := false)` (mặc định toàn hệ thống) hoặc `VuongNpc.apply_to(human)` biến `$Human` sẵn có trong [main.tscn](../../../../sim_vision/godot/scenes/main.tscn) thành Vương (flag thoát `--no-vuong`).
  - Đầu scan skinned: [scan_head_vuong.gd](https://github.com/QuangManhAI/Data-Science-Major-Project/blob/rl-v3-engage/sim_vision/godot/tools/scan_head_vuong.gd) — `vuong_head.obj` (27.157 verts sau cắt ống cổ `-135 mm`) skinned lên `Skeleton3D` của m06 với `Skin` 3 binds (`Bip01 Head / Neck / Spine2`), weights gradient theo chiều cao cổ (sọ/mặt `Head 1.0` → đáy ống `0.3 Neck + 0.7 Spine2`). `M06Neck` ẩn (alpha = 0).
  - Thân `Male_Adult_06` rigged: áo polo đỏ + quần recolor đen + đầy đủ anims `idle`/`walk`/sit (`human.tscn` AnimationLibrary).
- **Tập ảnh thật (`Real`)**: `data/raw/thu_video_3d/vuong/vuong_3a/` — frame trích từ video quay thật nhiều góc/khoảng cách của Vương (áo polo đỏ, quần đen sọc xanh, dép, kính).
- **Tập ảnh mô phỏng (`Sim`)**: `data/phase7/identity_capture/` — **1232 frame** `640×480` (FOV 70°, camera cao 1.2 m như robot): 11 identities × 2 poses (đứng/đi) × 7 khoảng cách (`1.0–6.0 m`) × 8 góc quay; 112 frame `vuong` được **re-capture sau khi chốt skinned head** (cùng lighting config `ambient 0.7`, fill `OmniLight 1.6`, SSAO).
- **Stack Vision của robot**:
  1. **Detector**: `yolov8n` fallback (COCO `person`, `conf = 0.25`) — xem §4.3 về weights production.
  2. **Face**: `YuNet` (`face_detection_yunet_2023mar.onnx`).
  3. **Body Re-ID**: `OSNet x0.25 MSMT17` (`512-D`).
- **Cách chấm Gallery 11 người**: Enroll tại `d = 2.0 m` (1 frame `v+0` hoặc 2 frame `v+0 + v+180`), truy vấn trên toàn bộ frame còn lại; đúng = giống người đã ghi nhớ hơn 10 người còn lại (rank-1).

---

## 2. Tóm tắt Kết quả Chính

![Grid Real vs Sim 2.0 m × 8 góc](./artifacts/vuong_real_vs_sim_grid.png)

- **ReID toàn thân `vuong` đạt 100% rank-1** ở cả 2 chế độ enroll (1 frame và 2 frames) trên 112 frame × mọi khoảng cách/góc — **không nhầm với identity nào** trong gallery 11 người.
- **Đầu scan là yếu tố định danh duy nhất**: thân `human_m06` trần (không đầu scan) chỉ đạt `28–33%` rank-1 và hay nhầm với `patient_m02` (cùng build NPC nam) → việc ghép `ScanHead` nâng `vuong` lên `100%` là đóng góp định lượng rõ ràng.
- **Detection Sim rất ổn**: YOLO `100%` ở `1–5 m`, `98%` ở `6 m`; YuNet face `100%` ở `≤ 3 m` (khi nhìn trước).
- **Skinned neck liền mạch**: flex test gật `~30°` và xoay `~45°` không hở khe, không lẹm cổ áo — vượt hạn chế gắn cứng `BoneAttachment3D` trước đó.
- **Tích hợp main scene**: 3× launch `main.tscn` sạch hoàn toàn (0 SCRIPT_ERROR); robot YOLO nhận Vương trong scene là `bệnh nhân` `79–88%` confidence.
- **Điểm cần lưu ý**: số liệu §4 hiện đo bằng `yolov8n` fallback; weights hospital production đang chờ file từ nhóm (§4.3). Ngưỡng chấp nhận p99 (`0.88–0.92` cosine) cho accept-rate thấp (`13–19%`) theo thiết kế conservative — rank-1 là metric vận hành.

---

## 3. Đánh giá Hình học, Khớp cổ & Skinning

| Metric / Kiểm tra | Kết quả | Bằng chứng |
|---|---|---|
| Đường ghép đầu–cổ (đứng yên) | PASS — không seam, không hở ở 8 góc | `vuong_real_vs_sim_grid.png` |
| Ống cổ scan giữ chiều cao tự nhiên | PASS — `CUT_Y_MM = -135`, `NECK_TUCK.y = -0.015` | grid, góc `v±45`, `v+0` |
| Co giãn cổ khi gật `~30°` | PASS — da cổ kéo mềm vào cổ áo | `vuong_neck_flex_nod.png` |
| Co giãn cổ khi xoay `~45°` | PASS — ống cổ xoắn theo `Neck/Spine2` | `vuong_neck_flex_turn.png` |
| Đồng màu da mặt–cổ | PASS — `M06Neck` ẩn, ống cổ scan phủ kín vành áo | grid |
| Animation `idle`/`walk` trên toàn skeleton | PASS — đầu scan đi theo xương `Head` | `main.tscn` runs, Phase 6 walk clips |
| Trang phục khớp Real | PASS — polo đỏ, quần đen, giày tối, kính, tóc đen | 6/6 góc đối chiếu |

![Flex test gật đầu ~30°](./artifacts/vuong_neck_flex_nod.png)

![Flex test xoay/nghiêng ~45°](./artifacts/vuong_neck_flex_turn.png)

> Khác với `Nhat_sgod` (đầu+thân scan nguyên khối gán named-bind), `Vuong` canonical dùng **đầu scan skinned trên thân rigged m06**: giữ được animation thật của thân + cổ co giãn theo 3 đốt xương, nhưng form áo/quần là của m06 (áo dài tay) chứ không phải trang phục thật. Biến thể thân scan nguyên khối (`scanbody`, đã vá sạch texture quần + ghép giày m06) vẫn dùng được qua `build(scanbody := true)` nhưng đứng tĩnh (PoseLock).

---

## 4. Benchmark AI Sim↔Real

Report đầy đủ: [vuong_identity_eval_phase7.md](./artifacts/vuong_identity_eval_phase7.md)
(enroll 2 cấu hình, 1232 frame, 1218 frame thử).

### 4.1. Detection & Face theo Khoảng cách

| Khoảng cách | YOLO detect (`person`) | YuNet face (khi nhìn trước) | Cỡ mặt (px) |
|---|---:|---:|---:|
| `1.0 m` | `100%` | `100%` | `73` |
| `1.5 m` | `100%` | `100%` | `46` |
| `2.0 m` | `100%` | `100%` | `34` |
| `3.0 m` | `100%` | `100%` | `21` |
| `4.0 m` | `100%` | `91%` | `14` |
| `5.0 m` | `100%` | `68%` | `12` |
| `6.0 m` | `98%` | `17%` | `9` |

### 4.2. ReID Rank-1 theo Khoảng cách, Góc nhìn & từng Identity

OSNet x0_25, enroll 1 frame @ `2.0 m` (bảng trái) — chi tiết 2-frame enroll trong report đính kèm:

| Khoảng cách | OSNet rank-1 (toàn gallery) | n |
|---|---:|---:|
| `1.0 m` | `85%` | 176 |
| `1.5 m` | `91%` | 176 |
| `2.0 m` | `92%` | 165 |
| `3.0 m` | `91%` | 176 |
| `4.0 m` | `90%` | 176 |
| `5.0 m` | `89%` | 176 |
| `6.0 m` | `87%` | 173 |

| Góc nhìn | OSNet rank-1 | n |
|---|---:|---:|
| trước (`0–45°`) | `91%` | 451 |
| ngang (`90°`) | `88%` | 305 |
| sau (`135–180°`) | `89%` | 462 |

| Identity | OSNet rank-1 | Hay nhầm với |
|---|---:|---|
| **`vuong` (m06 + ScanHead)** | **`100%`** | **–** |
| `human_m06` (thân trần) | `28%` | `patient_m02` |
| `patient_m02` | `68%` | `human_m06` |
| `patient_f02` | `97%` | `human_m06` |
| `medical_doctor` / `medical_nurse` | `99%` / `96%` | lẫn nhau |
| `patient_elder_*`, `patient_f08`, `patient_m05` | `96–100%` | – |

### 4.3. PENDING — Weights YOLO production

⚠️ **`yolo26n_hospital_robot_best_map92.6.pt` chưa có trên máy**: file không nằm trên Drive của tài khoản thực hiện (đã kiểm tra own files + Shared-with-me bằng rclone `gdrive_ro` readonly ngày 2026-12-10); đang chờ share từ Quang Mạnh/nhóm. Pipeline đã có fallback (`detector.py` resolve chain, `eval_capture.py --yolo`) nên số liệu §4 đo bằng `yolov8n` — detection trong Sim tương đương nhưng chưa phản ánh model production (lớp `patient`/`doctor` thay vì COCO `person`).

Khi nhận file → đặt vào `models/yolo26n_hospital_robot_v6_best/` rồi chạy lại:

```bash
sim_vision/python/.venv/bin/python -m identity.eval_capture \
    data/phase7/identity_capture --out sim_vision/reports/identity_eval_phase7.md
```

→ cập nhật lại §4.1–§4.2 (bảng này sẽ đổi `STATUS` sang FULL khi có số production).

---

## 5. Phân tích Lỗi (Error Analysis) & Khuyến nghị

1. **`human_m06` trần rank-1 thấp (`28–33%`)**:
   - Thân m06 không đầu scan bị nhầm với `patient_m02` (build nam tương tự) — nếu scene có cả hai NPC cùng loại thân thì ReID toàn thân không phân biệt nổi.
   - *Khuyến nghị*: giữ `ScanHead` cho mọi NPC cần định danh duy nhất; tránh spawn hai `human_m06` trần trong cùng gallery.
2. **Ngưỡng chấp nhận p99 quá conservative (`accept-rate 13–19%`)**:
   - Ngưỡng cosine `0.88–0.92` (phân vị 99% impostor) loại cả đúng người → hệ coi như mất dấu thay vì bám người lạ.
   - *Khuyến nghị*: vận hành theo rank-1 (argmax similarity) thay vì hard threshold, hoặc hiệu chỉnh lại ngưỡng trên phân phối thật của `vuong`.
3. **Face recall tụt ở `≥ 4 m`** (`91% → 17%`):
   - Mặt `< 16 px` ở `640×480` — giới hạn độ phân giải giống hệt lỗi của `Nhat_sgod` (§6 báo cáo Nhật).
   - *Khuyến nghị*: ReID toàn thân là kênh chính ở `> 3 m`; face chỉ dùng tầm giao tiếp.
4. **`scanbody` variant không dùng cho NPC động**:
   - Thân scan nguyên khối đã vá sạch texture nhưng `PoseLock` khóa skeleton → đứng tĩnh, không walk được.
   - *Khuyến nghị*: chỉ dùng `scanbody` cho still/turntable/marketing; NPC vận hành = canonical `m06 + ScanHead`.
5. **Áo m06 là dài tay, khác polo ngắn tay thật của Vương**:
   - Sai lệch duy nhất còn lại so với Real ở mức trang phục (ReID không bị ảnh hưởng — vẫn `100%`).
   - *Khuyến nghị*: nếu cần khớp tuyệt đối, cắt ngắn tay áo m06 trong Blender hoặc đánh giá thêm bản avatar AI (pack sẵn `data/avatar_ai_input/`).

---

## 6. Danh mục Biểu đồ, Dữ liệu & Bằng chứng

- **Biểu đồ/ảnh đi kèm trong báo cáo (tại `docs/experiments/benchmarks/vuong/artifacts/`)**:
  - [vuong_real_vs_sim_grid.png](./artifacts/vuong_real_vs_sim_grid.png) — Grid Real vs Sim `2.0 m × 8 góc` bản canonical.
  - [vuong_neck_flex_nod.png](./artifacts/vuong_neck_flex_nod.png) — Flex test gật đầu `~30°` (cổ skinned co giãn, không hở áo).
  - [vuong_neck_flex_turn.png](./artifacts/vuong_neck_flex_turn.png) — Flex test xoay `~45°`.
  - [vuong_main_scene.png](./artifacts/vuong_main_scene.png) — `main.tscn` với `$Human` = Vương (hành lang tầng 1).
  - [vuong_main_scene_yolo.png](./artifacts/vuong_main_scene_yolo.png) — Robot YOLO nhận Vương `bệnh nhân 88%` trong CAMERA TRƯỚC.
  - [vuong_identity_eval_phase7.md](./artifacts/vuong_identity_eval_phase7.md) — Report ReID/detection đầy đủ (2 cấu hình enroll).
- **Ảnh & dữ liệu kiểm tra trực quan nội bộ (`.gitignore`, chỉ xem cục bộ)**:
  - Stills 6 góc: `data/recon/vuong_body/final/stills_d2/` · `m06_skinned_head/stills_d2/`
  - Turntable CCW/CW + closeup: `data/recon/vuong_body/demo/*.mp4`
  - Scanbody-clean variant: `data/recon/vuong_body/final/real_vs_sim_scanbody_clean.png`
- **Báo cáo & artifact liên quan**:
  - [UYEN_RECONSTRUCTION_PHASE7_FINAL_RENDERING.md](https://github.com/QuangManhAI/Data-Science-Major-Project/blob/rl-v3-engage/reports/ariadne/UYEN_RECONSTRUCTION_PHASE7_FINAL_RENDERING.md) — Phase 7 log + acceptance.
  - Backup `NPC_VUONG_FINAL` (107 files, 134 MB, sha256 `49b88100…f1fb9b5`) → `gdrive:Ariadne/NPC_VUONG_FINAL/`.
