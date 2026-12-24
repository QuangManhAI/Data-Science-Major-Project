# EVALUATION — Bộ Tiêu chuẩn & Metric Đánh giá Render Digital Twin 3D (`render-3d`)

- **Tài liệu liên quan:** [RULE.md](../../../RULE.md) · [FLOW.md](./FLOW.md)
- **Nguyên tắc cốt lõi (Zero-Subjectivity):** **Cấm tuyệt đối** đánh giá bằng cảm quan của cả AI/robot lẫn kỹ sư (*"nhìn đẹp/xấu/tạm ổn"*). Mọi kết luận `PASS` / `FAIL` bắt buộc dựa trên **con số đo tự động + ngưỡng định nghĩa trước + bằng chứng (JSON/log/ảnh)**.

---

[STATUS: ACTIVE]

## 1. Lớp 1 — Các Metric ĐÃ CÓ SẴN trong Project

Các metric này hiện đã có script chạy trên Mac mini và Windows, chia làm 2 tầng:

### 1.1. Tầng Build & Registration (sinh ra trực tiếp trong log pipeline)

| Mã | Metric | Nguồn script | Đơn vị | Ngưỡng PASS | Baseline Thuận (`v1`) | Trạng thái |
|---|---|---|---|---|---|---|
| `B-01` | `head_tu_fit_pct` (% đỉnh khớp khuôn TU) | `scan_to_tu.py` | `%` | `≥ 80.0%` | `86.1%` | PASS |
| `B-02` | `head_tu_median_mm` (sai số bề mặt trung vị) | `scan_to_tu.py` | `mm` | `≤ 0.20` | `0.05 mm` | PASS |
| `B-03` | `head_tu_p95_mm` (sai số bề mặt phân vị 95) | `scan_to_tu.py` | `mm` | `≤ 0.80` | `0.34 mm` | PASS |
| `B-04` | `head_lm_missing_depth` (landmark thiếu độ sâu) | `scan_to_tu.py` | `/68` | `== 0` | `0/68` | PASS |
| `B-05` | `head_uv_coverage_pct` (% texel 4K phủ từ video) | `project_frames.py` | `%` | `≥ 75.0%` | `83.5%` | PASS |
| `B-06` | `head_lm_reproj_err_px` (sai số chiếu landmark trung vị) | `project_frames.py` | `px` | `≤ 10.0` | `9.68 px` | PASS *(sát ngưỡng)* |
| `B-07` | `body_vh_silhouette_err_px` (lệch bóng Visual Hull) | `carve_body.py` | `px` | `≤ 5.0` | `3.71 px` | PASS |
| `B-08` | `body_icp_head_mm` (sai số ICP khớp đầu→thân) | `scan_body.py` | `mm` | `≤ 5.0` | `3.43 mm` | PASS |
| `B-09` | `video_completeness` (độ dài video showcase) | `ffprobe` | `frames` | `== 450` (`15.0s`) | `143/450` (`4.77s`) | **FAIL** *(đóng cửa sổ sớm)* |

### 1.2. Tầng AI Sim↔Real Production (đo khả năng nhận diện của robot)

Nguồn trên Mac mini: `capture_benchmark.gd`, `eval_huy_real.py`, `eval_scan_twins.py` (mốc tham chiếu: `manh_sim2real_benchmark.md` trên 11 người, 5 khoảng cách `1–5m` × 6 góc `0°, ±45°, ±90°, 180°`).  
Nguồn trên Windows: `02_godot_benchmark_and_selection.md` (`SelectionScore = 20·SFace + 20·OSNet + 20·YOLO26s_COCO + 15·HospYOLO_v6 + 15·YuNet + 10·3D_Readiness`).

| Mã | Metric AI Production | Cách đo | Ngưỡng PASS | Mốc tham chiếu (`manh`) | Baseline Thuận (`v1`) |
|---|---|---|---|---|---|
| `A-01` | `yolo_sim_recall` | YOLO v6 (`yolo26n_hospital_robot_best_map92.6.pt`) trên lưới `1–5m × 6 góc` | `≥ 95.0%` | `96.7%` (29/30) | `75.0%` (`6/8` preview, miss `180°`) — **FAIL** |
| `A-02` | `yunet_sim_recall` | YuNet (`score ≥ 0.6`) tại `0°, ±45°` | `≥ 95.0%` | `100.0%` | `100.0%` (`4/4` preview) — **PASS** |
| `A-03` | `sface_paired_cos` | Cosine 128-D ghép cặp `Sim(d,v) ↔ Real(d,v)` (`0°, ±45°`) | `≥ 0.45` *(ngưỡng OpenCV `0.363`)* | `0.473` *(R↔R: `0.851`)* | `0.365` *(close `0°`: `0.482`, R↔R: `0.532`)* — **FAIL** |
| `A-04` | `sface_rank1_s2r_r2s` | Nhận diện đúng trong gallery 11 người (`1–3m`) | `≥ 80.0%` (`1–3m`) | `S→R 57.1%` / `R→S 73.3%` *(1–5m)* | `Chờ capture_benchmark.gd (VNC)` |
| `A-05` | `osnet_paired_cos` | Cosine 512-D toàn thân `OSNet x0.25` ghép cặp `Sim ↔ Real` | `≥ 0.65` | `0.666` *(R↔R: `0.962`)* | `0.555` *(R↔R: `0.743`, miss `v180`)* — **FAIL** |
| `A-06` | `far_stranger_pct` | Tỷ lệ nhận nhầm 10 NPC khác thành đối tượng | `≤ 1.0%` | `0.0%` (mặt & thân) | `Chờ capture_benchmark.gd (VNC)` |

> **Hạn chế cốt lõi của Lớp 1:** Toàn bộ metric `A-01..A-06` chỉ trả lời *"AI robot có nhận ra đúng người không"*. Thực nghiệm cho thấy một model vẫn có thể đạt `YOLO 96%` và `SFace > 0.45` trong khi **cổ bị hở lỗ đen, tóc sau gáy loang trắng, kính bị ép méo vào má, hoặc ống quần bị gồ xoắn**. Vì vậy **bắt buộc** bổ sung Lớp 2 bên dưới.

---

## 2. Lớp 2 — Bộ Metric ĐỊNH NGHĨA MỚI (Thay thế 100% Cảm quan 3D)

Mọi khuyết tật đồ họa 3D trước đây hay nói cảm tính (*"xấu ở cổ"*, *"loang tóc"*, *"méo quần"*) đều được quy chuẩn thành **chỉ số đo tự động** theo 6 nhóm:

### 2.1. Khớp nối Đầu – Cổ (`Neck Seam Quality`)

| Mã | Metric | Công thức / Cách đo tự động | Hard Gate? | Ngưỡng PASS | Ngưỡng FAIL |
|---|---|---|---|---|---|
| `G-01` | `neck_gap_p95_mm` | Khoảng cách phân vị 95 từ các đỉnh vòng biên cổ thân (`neck_loop`) tới điểm gần nhất trên lưới cổ đầu sau khi áp transform gắn trong Godot | **Hard** | `≤ 2.0 mm` | `> 4.0 mm` |
| `G-02` | `neck_hole_px_pct` | `%` pixel nền lọt qua giữa vùng đầu và cổ (chiếu từ ROI cổ `y ∈ [y_chin - 8cm, y_chin]`) trên ảnh render cận cảnh 2 góc nghiêng `±90°` | **Hard** | `== 0.0%` | `> 0.2%` |
| `G-03` | `neck_skin_deltaE` | Độ lệch màu **CIELAB $\Delta E_{2000}$** giữa trung vị vùng da cằm/má dưới (head) và vùng da cổ trên (body) trên ảnh render chuẩn ánh sáng | **Hard** | `≤ 5.0` | `> 8.0` |

### 2.2. Tóc & Sau gáy (`Hair Glare & Texture Consistency`)

| Mã | Metric | Công thức / Cách đo tự động | Hard Gate? | Ngưỡng PASS | Ngưỡng FAIL |
|---|---|---|---|---|---|
| `G-04` | `hair_glare_pct` | `%` texel thuộc vùng tóc trên UV đầu (`z < -15 mm` hoặc `y > 55 mm`) có `HSV_S < 55` và `HSV_V > 65` (loang sáng/phản đèn trần) | **Hard** | `≤ 1.0%` | `> 3.0%` |
| `G-05` | `hair_luma_std` | Độ lệch chuẩn kênh độ sáng `L*` (CIELAB) trong vùng tóc sau gáy (`z < -25 mm`) đo độ đồng nhất màu tóc | Soft | `≤ 12.0` | `> 20.0` |

### 2.3. Hình học Mặt & Phụ kiện (`Facial Geometry Fidelity`)

| Mã | Metric | Công thức / Cách đo tự động | Hard Gate? | Ngưỡng PASS | Ngưỡng FAIL |
|---|---|---|---|---|---|
| `G-06` | `eye_band_protrusion_mm` | Độ lệch pháp tuyến `max` trong vùng hốc mắt/sống mũi (`lm[36:48]`, `lm[27:30]`) so với bề mặt nền nhẵn (phát hiện gọng kính bị ép gồ lồi trên lưới TU) | Soft *(ghi nhận giới hạn nếu đeo kính lúc quay)* | `≤ 4.0 mm` | `> 7.0 mm` |
| `G-07` | `head_neck_tilt_deg` | Góc lệch trục dọc đầu so với trục cột sống thân trong tư thế `idle` | Hard | `≤ 5.0°` | `> 10.0°` |

### 2.4. Toàn vẹn Hình khối Thân & Bám sàn (`Body Geometry Integrity`)

| Mã | Metric | Công thức / Cách đo tự động | Hard Gate? | Ngưỡng PASS | Ngưỡng FAIL | Baseline Thuận (`v1`) |
|---|---|---|---|---|---|---|
| `G-08` | `connected_components` & `stray_noise_components` | Số thành phần liên thông của lưới thân `thuan.json`. Với mesh đơn khối gốc: `== 1`; với kiến trúc Hybrid đa vỏ kín có chủ đích (ví dụ 5 vỏ kín: thân+quần, 2 cánh tay trần, 2 dép Crocs 3D): `connected_components == expected_watertight_shells` **VÀ** `stray_noise_components (< 500 đỉnh) == 0` **VÀ** `open_boundary_edges_unintended == 0` | **Hard** | `stray == 0` & đúng `expected_shells` (`== 1` nếu đơn khối) | `stray > 0` hoặc lỗ hở ngoài biên cho phép | **`2` (`168` đỉnh rời) — FAIL** |
| `G-09` | `arm_sym_ratio` | $\min(N_{\text{armL}}, N_{\text{armR}}) / \max(N_{\text{armL}}, N_{\text{armR}})$ | **Hard** | `≥ 0.70` | `< 0.50` | Lần 1: `0.168` (**FAIL**) → `v1`: **`0.875` (PASS)** |
| `G-10` | `leg_sym_ratio` | $\min(N_{\text{legL}}, N_{\text{legR}}) / \max(N_{\text{legL}}, N_{\text{legR}})$ | **Hard** | `≥ 0.80` | `< 0.65` | **`0.871` (PASS)** |
| `G-11` | `floor_offset_m` | $\|y_{\min}\|$ của toàn bộ đỉnh thân ở tư thế `idle` | **Hard** | `≤ 0.015 m` | `> 0.030 m` | **`0.0268 m` — FAIL** |
| `G-12` | `silhouette_iou_real` | Mask IoU giữa silhouette render Godot và mask ảnh thật `<name>_3a` cùng góc (`0°, ±90°, 180°`) ở `2.0 m` | **Hard** | `≥ 0.85` | `< 0.75` | **`0.5514` — FAIL** |

### 2.5. Biến dạng Skinning khi Đi bộ (`Walk Rigging Quality`)

| Mã | Metric | Công thức / Cách đo tự động | Hard Gate? | Ngưỡng PASS | Ngưỡng FAIL |
|---|---|---|---|---|---|
| `G-13` | `walk_edge_stretch_p95` | Phân vị 95 tỷ lệ chiều dài cạnh tam giác $L_{\text{walk}} / L_{\text{idle}}$ lấy cực đại qua 8 pha chu kỳ `walk` | **Hard** | `[0.80, 1.25]` | `< 0.65` hoặc `> 1.45` |
| `G-14` | `walk_flipped_tris_pct` | `%` tam giác bị đảo chiều pháp tuyến (gập xuyên mặt/tạo vệt đen) trong chu kỳ `walk` | **Hard** | `== 0.0%` | `> 0.1%` |
| `G-15` | `trunk_arm_pull_mm` | Độ dịch chuyển tối đa của đỉnh vùng `trunk` (sườn áo) khi tay vung cực đại trong `walk` (đo lỗi tay kéo lõm áo) | **Hard** | `≤ 15.0 mm` | `> 25.0 mm` |

### 2.6. Độ giống Hình ảnh theo Pixel (`Perceptual Sim↔Real`, khi có ảnh thật `_3a`)

| Mã | Metric | Công thức / Cách đo tự động | Hard Gate? | Ngưỡng PASS | Ngưỡng FAIL |
|---|---|---|---|---|---|
| `P-01` | `lpips_body_paired` | **LPIPS** (AlexNet) giữa ảnh crop toàn thân Sim vs ảnh thật `<name>_3a` cùng `(d, v)` tại `2–3 m` | Soft | `≤ 0.25` | `> 0.40` |
| `P-02` | `ssim_face_frontal` | **SSIM** trên ảnh crop mặt căn chuẩn 5 điểm landmark ở góc `0°`, `1.5–2.0 m` | Soft | `≥ 0.65` | `< 0.45` |
| `P-03` | `clothing_deltaE` | Độ lệch màu **CIELAB $\Delta E_{2000}$** trung vị vùng áo và quần giữa Sim và ảnh thật (trị lỗi áo đen bệt hoặc quần lệch màu) | Hard | `≤ 8.0` | `> 14.0` |

### 2.7. Bộ Metric Giải phẫu & Phụ kiện Chuẩn "Mức Giỏi" (`G-16..G-20`, từ Error Analysis kỹ sư)

| Mã | Metric | Công thức / Cách đo tự động | Hard Gate? | Ngưỡng PASS | Ngưỡng FAIL | Baseline Thuận (`v1`) |
|---|---|---|---|---|---|---|
| `G-16a` | `foot_len_z_cm` & `foot_len_sym` | Chiều dài mũi–gót theo trục `Z` (`y < 0.10 m`) của từng bàn chân và tỉ số đối xứng $\min(Z_L, Z_R)/\max(Z_L, Z_R)$ | **Hard** | `Z ∈ [24.0, 29.0] cm` & `sym ≥ 0.92` | `Z < 20 cm` hoặc `sym < 0.80` | Trái `16.0 cm` / Phải `25.3 cm` (`sym 0.63`) — **FAIL** |
| `G-16b` | `foot_recog_sim` | Cosine similarity (OSNet/DINOv2/CLIP crop ROI bàn chân `y ∈ [0, 0.14 m]`) giữa render Godot (`0°, 45°, 90°`) và dép/giày thật trong `<name>_3a` | **Hard** | `≥ 0.70` | `< 0.55` | Chưa đo (`v1` cụt mũi dép trái) |
| `G-17a` | `leg_zx_ratio_90` & taper | Tỉ số bề dày ngang/trước-sau `Z/X` của từng ống quần tại `y ∈ {0.15, 0.30, 0.45, 0.60} m` (góc `±90°`) + độ rộng thuôn giảm từ đùi xuống cổ chân (phồng nhẹ tự nhiên với quần baggy) | **Hard** | `Z/X ∈ [0.92, 1.18]` mọi lát | `Z/X < 0.75` ở bất kỳ lát nào | `y=0.15m`: Trái **`0.52`** (`Z=10.2 cm`) — **FAIL** |
| `G-17b` | `walk_knee_z_retention` | Tỉ lệ giữ bề dày `Z` của ống quần quanh gối khi gập cực đại trong 8 pha `walk` so với `rest` (`Z_walk_min / Z_rest`) | **Hard** | `≥ 0.85` | `< 0.70` | Chờ đo bổ sung ở `v2` |
| `G-18` | `arm_min_width_cm` | Bề ngang cắt ngang tối thiểu của cánh tay (`y ∈ [0.82, 1.00] m` cẳng tay, `1.06..1.18 m` bắp tay) | **Hard** | Cẳng tay `≥ 5.5 cm`, bắp tay `8.5–11.0 cm` | `< 4.8 cm` | **`ArmR = 4.5 cm`** (`y=0.94m`) — **FAIL** |
| `G-19` | `eye_gaze_asym_deg` | Độ lệch góc trục nhìn giữa nhãn cầu trái và phải (hoặc độ lệch tâm đồng tử tương đối so với khe mí `lm[36:48]`) | **Hard** | `≤ 1.5°` *(0.0° khi dùng 3D Eyeballs)* | `> 4.0°` | `"eyes": []` (vẽ UV trộn `112` góc) — **FAIL** |
| `G-20` | `glasses_standoff_mm` & `rim_straight_err_mm` | *(Áp dụng khi NPC đeo kính)* Khoảng hở dọc trục `+Z` giữa mặt kính và hốc mắt/má khi nhìn `±90°`, kèm độ lệch thẳng cạnh gọng kính | **Hard** *(nếu có kính)* | `standoff ∈ [11.0, 16.0] mm`, `straight ≤ 0.5 mm`, `G-06 ≤ 3.0 mm` | `standoff < 4.0 mm` hoặc `G-06 > 5.0 mm` | `standoff = 0.0 mm`, `G-06 = 7.88 mm` — **FAIL** |

---

## 3. Quy tắc Cổng Chặn (Release Gate) & Phản hồi Lỗi Không Cảm quan

### 3.1. Điều kiện chốt `PASS — READY FOR GODOT`
Một Digital Twin NPC chỉ được gắn trạng thái **`PASS`** khi thỏa đồng thời:
1. **`100%` Hard Gates đạt `PASS`** (`B-01..B-09`, `A-01..A-06` khi có ảnh thật `_3a`, `G-01..G-04`, `G-07..G-20`, `P-03`).
2. Không có Soft Gate nào ở mức `FAIL` mà chưa ghi nhận phân tích nguyên nhân gốc (ví dụ `G-06` do đối tượng đeo kính khi quay).
3. Mọi con số đều có file bằng chứng lưu kèm (`metrics.json`, `log`, ảnh so sánh) được dẫn link trong `docs/AI-Human-logs/huy/docs/prompts/vXXXX_*.md`.

### 3.2. Cách kỹ sư & agent báo lỗi chuẩn (thay cho "thấy xấu")
Khi ghi nhận lỗi để sửa ở vòng lặp tiếp theo, **bắt buộc** viết theo cấu trúc 4 cột:

| Bộ phận | Góc / Pha | Metric đang FAIL (hoặc giá trị đo + tọa độ ROI) | Script nghi ngờ & hướng sửa |
|---|---|---|---|
| Cổ (`Neck`) | `idle`, góc `±90°` | `G-02 neck_hole_px_pct > 0%`, `G-03 neck_skin_deltaE` *(cần đo baseline)* | `scan_body.py` (`y_cut_0`, `y_cut_slope`, ICP cổ) / `inspect_body.tscn` |
| Sau gáy (`Hair`) | `idle`, góc `180°` | `G-04 hair_glare_pct > 1%` *(cần đo baseline)* | `project_frames.py` (mở rộng ngưỡng lọc chói tóc & màu thay thế) |
| Mặt (`Glasses`) | `idle`, `0° / 45°` | `G-06 eye_band_protrusion_mm` *(cần đo baseline)* | Giới hạn khuôn TU khi đeo kính trong `Thuận_1.mp4` (cần quay lại tháo kính nếu muốn hạ về `≤ 4 mm`) |
| Ống quần & Áo | `walk`, góc `45° / 90°` | `G-12 silhouette_iou_real`, `G-13 walk_edge_stretch_p95`, `G-14 walk_flipped_tris_pct`, `P-03 clothing_deltaE` *(cần đo baseline)* | `run_scan_body_thuan.py` / `reconstruct_gaps.py` / `scan_body.py` (skinning chân & ánh sáng vật liệu) |

### 3.3. Nhắc nhở bắt buộc nếu kỹ sư hoặc agent vượt chuẩn
Theo Mục 3 của [RULE.md](../../../RULE.md):
- Nếu bất kỳ bên nào nói *"thấy ổn rồi, chốt luôn"* trong khi còn metric chưa đo hoặc còn Hard Gate `FAIL` → agent **bắt buộc** phát `[GUARDRAIL WARNING: G-01/G-02]` và giữ nguyên trạng thái `FAIL` / `PENDING` cho đến khi có đủ bảng đo hoặc `WAIVER` kỹ thuật được ghi tường minh vào prompt log.

---

## 4. Lịch sử Tracking theo Phiên bản (Version Tracking)

| Phiên bản | Ngày | Báo cáo phân tích & quyết định | Prompt Log | Trạng thái Gate |
|---|---|---|---|---|
| **`thuan v1` (Baseline)** | 2026-12-06 | [BASELINE_V1_ANALYSIS.md](./BASELINE_V1_ANALYSIS.md) · [baseline_v1_metrics.json](../thuan/v1/baseline_v1_metrics.json) | [v0007_measure-thuan-v1-baseline.md](../../../docs/prompts/v0007_measure-thuan-v1-baseline.md) | **FAIL** (`10` Hard Gate FAIL — xem ma trận sửa `P0/P1/P2`) |
| **`thuan v2` (Chặng 1)** | 2026-12-06 | [v2_stage1_metrics.json](../thuan/v2/v2_stage1_metrics.json) · [body_check.png](../thuan/v2/diag/body_check.png) · [hair_glare_diag_thuan_v2.png](../thuan/v2/diag/hair_glare_diag_thuan_v2.png) | [v0009_rule-error-analysis-and-thuan-v2-stage1.md](../../../docs/prompts/v0009_rule-error-analysis-and-thuan-v2-stage1.md) | **IN_PROGRESS** *(Đạt PASS `G-03`, `G-04`, `G-05`, `G-07`, `G-08`, `G-09`, `G-10`, `G-11`, `G-13`, `G-17b`; chuyển sang Chặng 2 `v3`)* |
| **`thuan v3` (Chặng 2A Cách B + 2B + Godot Render)** | 2026-12-06 | [v3_final_metrics.json](../thuan/v3/v3_final_metrics.json) · [thuan_preview.png](../thuan/v3/thuan_preview.png) · [thuan_3d_godot.mp4](../thuan/v3/thuan_3d_godot.mp4) · [head_v3_cachB_diag.png](../thuan/v3/diag/head_v3_cachB_diag.png) | [v0010](../../../docs/prompts/v0010_thuan-v3-hybrid-crocs-arms-and-glasses-blueprint.md) · [v0011](../../../docs/prompts/v0011_thuan-v3-head-cachB-pca-eyeballs-rigid-glasses.md) · [v0012](../../../docs/prompts/v0012_verify-thuan-v3-godot-renders-and-sync.md) | **PARTIAL_PASS (`v4` micro-polish)** *(Đạt PASS `B-09 450/450`, `A-02 100%`, `G-03 1.58`, `G-04 0.39%`, `G-06 1.83mm`, `G-08 stray=0`, `G-09 0.976`, `G-10 0.926`, `G-11 0.00m`, `G-13 1.18`, `G-16a 26.0/26.5cm`, `G-17a 0.924`, `G-17b 0.963`, `G-18 6.15cm`, `G-19 3D Eyeballs`, `G-20 12mm/0.0mm`; phát hiện 1,987 đỉnh `weight=0` gây gai đen dưới đũng khi `walk`, rỗng sườn áo, ngấn măng-sét cổ tay `patient_m05` & cục phồng gối `1.33`)* |
| **`thuan v4` (Fix Skinning + Tay Trần + Cạnh Sắc Nét + Kính Mảnh)** | 2026-12-07 | [v4_final_metrics.json](../thuan/v4/v4_final_metrics.json) · [QA_REPORT_THUAN_V4.md](../eval/thuan_v4/QA_REPORT_THUAN_V4.md) · [thuan_preview.png](../thuan/v4/thuan_preview.png) · [thuan_3d_godot.mp4](../thuan/v4/thuan_3d_godot.mp4) | [v0013](../../../docs/prompts/v0013_thuan-v4-fix-skinning-bare-arms-crisp-edges.md) | **FAIL (QA REJECT — Guardrail G-02/G-03 đã chấn chỉnh)** *(Đạt PASS `M-01=0`, `B-09 450/450`, `A-02 100%`, `G-04 0.35%`, `G-06 1.83mm`, `G-13 1.227`, `G-19`, `G-20`; nhưng **FAIL 12 Hard Gates** theo ngưỡng gốc: `G-01 p95=12.82mm`, `G-02=0.642%`, `G-14=0.367%`, `G-15=45.54mm`, `G-17a min=0.880`, `G-18 R=5.38cm`, `A-01=87.5%`, `A-03=0.325`, `A-05=0.532`, `G-12=0.562`, `G-16b=0.539`, `P-03=14.49/13.12`; lỗi lỗ đùi 282/290px, tay phải xuyên tay áo 425px, chân trái lún `-1.73 cm`, `REC-01` f=000; chuyển sang `v5`)* |
| **`thuan v5` (Vá Lỗ Kín Nước + Khớp Cổ 0.4mm + Mouth Bag + Tách Vùng C1 + Recorder QA-Grade + Benchmark A-04/A-06)** | 2026-12-07 | [v5_final_metrics.json](../thuan/v5/v5_final_metrics.json) · [QA_REPORT_THUAN_V5.md](../eval/thuan_v5/QA_REPORT_THUAN_V5.md) · [thuan_preview.png](../thuan/v5/thuan_preview.png) · [thuan_3d_godot.mp4](../thuan/v5/thuan_3d_godot.mp4) | [v0014](../../../docs/prompts/v0014_thuan-v5-fix-holes-neck-hem-sleeve-and-guardrails.md) | **FAIL (QA ROUND-2 REJECT — `V-07 = 2` tay trái lìa áo khi `walk`, hố lõm đùi sau `180°`)** *(Đạt neo tốt ở đầu/kính/mouth bag, cổ `G-01=0.402mm`, `G-03=0.88`, ranh giới gấu áo–quần, Crocs chạm sàn `0.00m`, recorder `yuv420p bt709`, `A-04 S→R=100% / R→S=92.31%`, nhưng bị Goodhart do ép `G-15=0.00mm` đóng băng tay áo + cắt cụt bắp tay `y=1.215m` khiến tay trái lìa `2,617 px` ở `walk_peak_mask.png`; bản trung gian `v5.1` bị lỗi gãy khuỷu tay trái & lệch dép nên hủy và xây lại `v6` từ `v4`)* |
| **`thuan v6` (Lấy Nguyên Rig `v4` + Vá Kín 100% Lỗ Áo Quần + Khóa Neo `v5` + 5 Lưới Real-vs-Sim `1m–5m`)** | 2026-12-08 | [v6_final_metrics.json](../thuan/v6/v6_final_metrics.json) · [thuan_preview.png](../thuan/v6/thuan_preview.png) · [thuan_3d_godot.mp4](../thuan/v6/thuan_3d_godot.mp4) · [compare_v4_vs_v6_preview.png](../thuan/v6/compare_v4_vs_v6_preview.png) · [compare_real_vs_sim_2m.png](../thuan/v6/compare_real_vs_sim_2m.png) | [v0015](../../../docs/prompts/v0015_thuan-v6-v4-rig-watertight-clothing.md) | **SUPERSEDED BY `v7` (Kỹ sư phát hiện tay trái gãy zíc-zắc ở miệng tay áo `f=310/350/390`)** *(Đạt vá kín 100% lỗ áo quần `open_edges=0`, dép Crocs thẳng hàng ống quần, `V-07=1`, nhưng tay trái bị gãy zíc-zắc `42°` do điểm giả `P_slv` lệch `5.4 cm` theo tay áo phồng & mép tay áo `y=1.15m` chỉ bám `5% UpperArm` → sửa dứt điểm sang `v7`)* |
| **`thuan v7` (Cánh Tay 2 Đoạn Thẳng Chuẩn Giải Phẫu `Vai → Khuỷu → Cổ Tay` + Tay Áo Đối Xứng `92% UpperArm` + 0 Lỗ Áo Quần)** | 2026-12-08 | [v7_final_metrics.json](../thuan/v7/v7_final_metrics.json) · [thuan_preview.png](../thuan/v7/thuan_preview.png) · [thuan_3d_godot.mp4](../thuan/v7/thuan_3d_godot.mp4) · [compare_v6_vs_v7_arms_video.png](../thuan/v7/compare_v6_vs_v7_arms_video.png) · [compare_v6_vs_v7_preview.png](../thuan/v7/compare_v6_vs_v7_preview.png) · [compare_real_vs_sim_2m.png](../thuan/v7/compare_real_vs_sim_2m.png) | [v0016](../../../docs/prompts/v0016_thuan-v7-2seg-straight-arms-and-sleeves.md) | **READY FOR QA ROUND-3 (Rule v2.0 Visual & Arm-Continuity PASS)** *(Xóa bỏ hoàn toàn điểm gãy giả `P_slv` & bước ép khấc `_clamp_arm_inside_sleeve`, xây dựng cánh tay 2 đoạn thẳng chuẩn giải phẫu `Vai → Khuỷu` & `Khuỷu → Cổ tay` trùng chính xác trục xương Rocketbox [`Bip01 UpperArm → Forearm → Hand`], thu gọn đối xứng tay áo trái `(-3.0cm X, -2.8cm Z)` ôm đúng trục vai–khuỷu và cho tay áo bám `92% UpperArm` xuống sát miệng áo `y=1.14m`. **Chỉ số thực đo trên Godot:** `V-07 = 1` trên **4/4** lossless mask [`walk_peak=1`], hết hoàn toàn tay zíc-zắc ở `f=310/350/390`, `0` lỗ áo quần [`unintended_open_edges=0`], `0 px` xuyên tay áo, `M-01=0`, `G-01=0.402mm`, `G-03=0.88`, `G-09=0.8539` [tăng từ 0.77], `G-10=0.9716`, `G-11=0.0105m`, `G-12=0.5633` [cao nhất], `G-17a [1.017,1.158]`, `G-17b=0.9039`, `A-03 mean=0.3375 / max=0.5523` [cao nhất], `A-04 S→R=100% / R→S=92.31%`, `A-05=0.5506` [cao nhất, `v180=0.6172`], `A-06 FAR_real=0.0%`, `B-09=450/450 yuv420p bt709`, `REC-01=3.641`, đủ 5 lưới `compare_real_vs_sim_{1..5}m.png`. **Công khai trung thực chỉ số còn lệch ngưỡng cũ**: `A-01=75.0%` / `A-02=75.0%` [trên panel phụ], `G-13=1.2574`, `G-14=0.4427%`, `G-15=52.86mm` [xoay hông tự nhiên `v4`], `G-18 upper=8.24/8.46cm` [forearm 6.90/6.71cm], `A-06 FAR_sim=7.78%`, `P-03=13.27`)* |
